/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave 1 Lane A (P5 + P6 + P7): Comprehensive CPU + GPU Verification,
 * V4.1 Visual-Forensics Regression Tests, CUDA-Graph Capture Check,
 * [0, 0, 0] B VRAM Leak Check, and 6 MP Performance Benchmark.
 */
#include "fdit_optical_v4.h"
#include "fdit_seedvr2.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static int g_pass = 0;
static int g_fail = 0;

static void chk(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
        std::printf("  [PASS] %s\n", msg);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", msg);
    }
}

static inline float srgb_to_lin(float c) {
    c = std::min(std::max(c, 0.0f), 1.0f);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

struct OkLab { float L, a, b; };

static inline OkLab lin_to_oklab(float r, float g, float b) {
    const float l = std::cbrt(std::max(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b, 0.0f));
    const float m = std::cbrt(std::max(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b, 0.0f));
    const float s = std::cbrt(std::max(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b, 0.0f));
    return {
        0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s,
        1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
        0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s
    };
}

static inline void oklab_to_lin(float L, float a, float b, float& r, float& g, float& bl) {
    const float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
    const float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
    const float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
    const float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r  = std::min(std::max( 4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s, 0.0f), 1.0f);
    g  = std::min(std::max(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s, 0.0f), 1.0f);
    bl = std::min(std::max(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s, 0.0f), 1.0f);
}

static uint64_t rng_next(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rng_gauss(uint64_t& s) {
    const double u1 = std::max(1e-12, (static_cast<double>(rng_next(s) >> 11) + 0.5) / 9007199254740992.0);
    const double u2 = static_cast<double>(rng_next(s) >> 11) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}

static void host_blur_2d(std::vector<float>& img, int W, int H, float sigma) {
    const int rad = std::max(1, static_cast<int>(std::ceil(3.0f * sigma)));
    std::vector<float> k(static_cast<size_t>(rad + 1));
    float sum = 1.0f; k[0] = 1.0f;
    for (int i = 1; i <= rad; ++i) {
        k[static_cast<size_t>(i)] = std::exp(-0.5f * static_cast<float>(i * i) / (sigma * sigma));
        sum += 2.0f * k[static_cast<size_t>(i)];
    }
    for (float& v : k) v /= sum;
    std::vector<float> tmp(img.size());
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float a = k[0] * img[static_cast<size_t>(y * W + x)];
            for (int i = 1; i <= rad; ++i) {
                a += k[static_cast<size_t>(i)] * (
                    img[static_cast<size_t>(y * W + std::max(x - i, 0))] +
                    img[static_cast<size_t>(y * W + std::min(x + i, W - 1))]);
            }
            tmp[static_cast<size_t>(y * W + x)] = a;
        }
    }
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float a = k[0] * tmp[static_cast<size_t>(y * W + x)];
            for (int i = 1; i <= rad; ++i) {
                a += k[static_cast<size_t>(i)] * (
                    tmp[static_cast<size_t>(std::max(y - i, 0) * W + x)] +
                    tmp[static_cast<size_t>(std::min(y + i, H - 1) * W + x)]);
            }
            img[static_cast<size_t>(y * W + x)] = a;
        }
    }
}

struct DevBuf {
    void* p = nullptr;
    size_t sz = 0u;
    bool alloc(size_t bytes) {
        free();
        if (bytes == 0u) return true;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { p = nullptr; return false; }
        sz = bytes;
        return true;
    }
    void free() { if (p) { cudaFree(p); p = nullptr; } sz = 0u; }
    ~DevBuf() { free(); }
    float* f32() const { return static_cast<float*>(p); }
    uint8_t* u8() const { return static_cast<uint8_t*>(p); }
};

static size_t used_vram_bytes() {
    size_t f = 0u, t = 0u;
    cudaDeviceSynchronize();
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return 0u;
    return t - f;
}

static bool rubric_all_finite(const FditOpticalRubric& r) {
    return std::isfinite(r.moire_ab_std) && std::isfinite(r.flat_rms) &&
           std::isfinite(r.clump_fine_ratio) && std::isfinite(r.ac1_h) &&
           std::isfinite(r.ac1_v) && std::isfinite(r.esf_10_90_p20_px) &&
           std::isfinite(r.esf_10_90_med_px) && std::isfinite(r.nyquist_pct) &&
           std::isfinite(r.weave_hf_energy) && std::isfinite(r.skin_mask_frac) &&
           std::isfinite(r.halo_overshoot_p90) && std::isfinite(r.clip_hi_frac);
}

/* ---- 1. API Guard & Security Checks ---- */
static void test_api_guards() {
    std::printf("\n=== [1] API Guards, NaN/Inf & Overlap Checks ===\n");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    DevBuf buf;
    chk(buf.alloc(1024u * sizeof(float)), "alloc small scratch");

    FditVaeDespikeConfig dc{};
    fdit_vae_despike_default_config(&dc);
    chk(fdit_vae_despike_rgb_f32(nullptr, buf.f32(), 8, 8, &dc, nullptr, 0, nullptr, nullptr) == FDIT_OPT_ERR_ARG,
        "despike rejects nullptr src");
    chk(fdit_vae_despike_rgb_f32(buf.f32(), buf.f32() + 3, 8, 8, &dc, nullptr, 0, nullptr, nullptr) == FDIT_OPT_ERR_ARG,
        "despike rejects partial overlap");
    dc.dgr_thresh = qnan;
    chk(fdit_vae_despike_rgb_f32(buf.f32(), buf.f32(), 8, 8, &dc, nullptr, 0, nullptr, nullptr) == FDIT_OPT_ERR_ARG,
        "despike rejects NaN threshold");

    chk(fdit_quantize_rgb_f32_to_u8_tpdf(buf.f32(), buf.u8(), 8, 8, 0, 0, 0, 1u, FDIT_DITHER_TPDF_PHILOX, nullptr) == FDIT_OPT_ERR_ARG,
        "tpdf quantize rejects overlapping in/out");
    chk(fdit_quantize_rgb_f32_to_u8_tpdf(buf.f32(), buf.u8() + 900, 8, 8, 0, 0, 0, 1u, 99, nullptr) == FDIT_OPT_ERR_ARG,
        "tpdf quantize rejects invalid mode");

    chk(fdit_resize_mks2021_linear_f32(buf.f32(), 8, 8, buf.f32(), 4, 4, 1.0f, 0.014f, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG,
        "mks2021 rejects overlapping in/out");
    chk(fdit_resize_mks2021_linear_f32(buf.f32(), 8, 8, buf.f32() + 512, 4, 4, qnan, 0.014f, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG,
        "mks2021 rejects NaN ar_strength");

    FditOpticalV4Config vc{};
    fdit_optical_v4_default_config(&vc, FDIT_OPT_PRESET_V41_SUPERSAMPLE);
    chk(fdit_darkroom_optical_v4_f32(buf.f32(), 16, 16, nullptr, 0, 0, buf.f32(), 8, 8, &vc, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG,
        "optical_v4 rejects in==out when resizing");
    vc.rl_sigma = qnan;
    chk(fdit_darkroom_optical_v4_f32(buf.f32(), 8, 8, nullptr, 0, 0, buf.f32(), 8, 8, &vc, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG,
        "optical_v4 rejects NaN rl_sigma");

    FditOpticalRubric rub{};
    chk(fdit_optical_rubric_eval_rgb_f32(nullptr, 8, 8, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &rub) == FDIT_OPT_ERR_ARG,
        "rubric rejects nullptr image");

    /* [P1-2] Misaligned d_ws (+4 B / +1 B) and misaligned float* image pointer rejected */
    {
        DevBuf ws_big, img_a, img_b;
        const size_t wsb_v4 = fdit_darkroom_optical_v4_ws_bytes(16, 16, 16, 16);
        const size_t wsb_mk = fdit_resize_mks2021_ws_bytes(16, 16, 8, 8);
        const size_t wsb_ds = fdit_vae_despike_ws_bytes(16, 16, FDIT_DESPIKE_ISOLATED_8N);
        chk(wsb_ds >= 16u * 16u * 3u * sizeof(float) && (wsb_ds & 255u) == 0u,
            "despike ISOLATED_8N ws_bytes returns 256-B aligned rgb_bytes");
        chk(ws_big.alloc(std::max(wsb_v4, wsb_ds) + 64u) &&
            img_a.alloc(16u * 16u * 3u * sizeof(float) + 16u) &&
            img_b.alloc(16u * 16u * 3u * sizeof(float) + 16u), "alloc alignment test bufs");
        void* ws_p4 = static_cast<void*>(ws_big.u8() + 4u);
        void* ws_p1 = static_cast<void*>(ws_big.u8() + 1u);
        const float* img_p1 = reinterpret_cast<const float*>(img_a.u8() + 1u);
        chk(fdit_vae_despike_rgb_f32(img_a.f32(), img_a.f32(), 16, 16, nullptr, ws_p4, wsb_ds, nullptr, nullptr) == FDIT_OPT_ERR_ARG &&
            fdit_vae_despike_rgb_f32(img_a.f32(), img_a.f32(), 16, 16, nullptr, ws_p1, wsb_ds, nullptr, nullptr) == FDIT_OPT_ERR_ARG &&
            fdit_vae_despike_rgb_f32(img_p1, img_b.f32(), 16, 16, nullptr, nullptr, 0u, nullptr, nullptr) == FDIT_OPT_ERR_ARG &&
            fdit_vae_despike_rgb_f32(img_a.f32(), img_a.f32(), 16, 16, nullptr, ws_big.p, 16u, nullptr, nullptr) == FDIT_OPT_ERR_ARG,
            "despike rejects +4B/+1B misaligned d_ws, misaligned float*, & undersized in-place d_ws");
        chk(fdit_resize_mks2021_linear_f32(img_a.f32(), 16, 16, img_b.f32(), 8, 8, 1.0f, 0.01f, ws_p4, wsb_mk, nullptr) == FDIT_OPT_ERR_ARG &&
            fdit_resize_mks2021_linear_f32(img_a.f32(), 16, 16, img_b.f32(), 8, 8, 1.0f, 0.01f, ws_p1, wsb_mk, nullptr) == FDIT_OPT_ERR_ARG,
            "mks2021 rejects +4B/+1B misaligned d_ws");
        FditOpticalV4Config vc_ok{};
        fdit_optical_v4_default_config(&vc_ok, FDIT_OPT_PRESET_V3_FAST);
        chk(fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &vc_ok, ws_p4, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG &&
            fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &vc_ok, ws_p1, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG &&
            fdit_darkroom_optical_v4_f32(img_p1, 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &vc_ok, ws_big.p, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG,
            "optical_v4 rejects +4B/+1B misaligned d_ws & misaligned float*");

        /* [P1-4] NaN/invalid FditFaceRoi + 10 newly checked config floats + gamma cap + sigma=1e38f */
        FditFaceRoi bad_roi_nan{qnan, 0.0f, 10.0f, 10.0f, 1.0f, 0};
        FditFaceRoi bad_roi_inv{10.0f, 0.0f, 5.0f, 10.0f, 1.0f, 0};
        FditFaceRoi bad_roi_wt{0.0f, 0.0f, 10.0f, 10.0f, 1.5f, 0};
        vc_ok.skin_mode = FDIT_SKIN_FACE_ROI;
        vc_ok.num_face_rois = 1;
        vc_ok.face_rois = &bad_roi_nan;
        const bool roi_rej_nan = (fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &vc_ok, ws_big.p, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG);
        vc_ok.face_rois = &bad_roi_inv;
        const bool roi_rej_inv = (fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &vc_ok, ws_big.p, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG);
        vc_ok.face_rois = &bad_roi_wt;
        const bool roi_rej_wt = (fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &vc_ok, ws_big.p, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG);
        std::vector<float> h_zero(16u * 16u * 3u, 0.25f);
        const bool rub_rej_nan = (fdit_optical_rubric_eval_rgb_f32(h_zero.data(), 16, 16, 0, nullptr, FDIT_SKIN_FACE_ROI, &bad_roi_nan, 1, &rub) == FDIT_OPT_ERR_ARG);
        chk(roi_rej_nan && roi_rej_inv && roi_rej_wt && rub_rej_nan,
            "optical_v4 & rubric reject NaN/inverted/out-of-range FditFaceRoi");

        float FditOpticalV4Config::* const ten_fields[10] = {
            &FditOpticalV4Config::coh_e_lo, &FditOpticalV4Config::coh_e_hi,
            &FditOpticalV4Config::edge_e_lo, &FditOpticalV4Config::edge_e_hi,
            &FditOpticalV4Config::corner_lam2_lo, &FditOpticalV4Config::corner_lam2_hi,
            &FditOpticalV4Config::corner_ratio_lo, &FditOpticalV4Config::corner_ratio_hi,
            &FditOpticalV4Config::weave_ortho_lo, &FditOpticalV4Config::weave_ortho_hi,
        };
        int rej10 = 0;
        for (int k = 0; k < 10; ++k) {
            FditOpticalV4Config t_nan{}, t_neg{};
            fdit_optical_v4_default_config(&t_nan, FDIT_OPT_PRESET_V3_FAST);
            fdit_optical_v4_default_config(&t_neg, FDIT_OPT_PRESET_V3_FAST);
            t_nan.*(ten_fields[k]) = qnan;
            t_neg.*(ten_fields[k]) = -0.01f;
            if (fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &t_nan, ws_big.p, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG &&
                fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &t_neg, ws_big.p, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG) {
                ++rej10;
            }
        }
        FditOpticalV4Config t_cap{}, t_gam{};
        fdit_optical_v4_default_config(&t_cap, FDIT_OPT_PRESET_V3_FAST);
        fdit_optical_v4_default_config(&t_gam, FDIT_OPT_PRESET_V3_FAST);
        t_cap.d2_thresh_cap = -0.1f;
        t_gam.noise_gamma = 5.0f;
        chk(rej10 == 10 &&
            fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &t_cap, ws_big.p, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG &&
            fdit_darkroom_optical_v4_f32(img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &t_gam, ws_big.p, wsb_v4, nullptr) == FDIT_OPT_ERR_ARG,
            "optical_v4 rejects NaN/negative on all 10 tensor/weave floats, neg d2_thresh_cap & noise_gamma>4");

        cudaMemcpy(img_a.p, h_zero.data(), h_zero.size() * sizeof(float), cudaMemcpyHostToDevice);
        FditOpticalV4Config t_huge{};
        fdit_optical_v4_default_config(&t_huge, FDIT_OPT_PRESET_V3_FAST);
        t_huge.chroma_lock_sigma = 1e38f;
        t_huge.st_sigma_d = 1e38f;
        t_huge.st_sigma_i = 1e38f;
        t_huge.rl_sigma = 1e38f;
        const int32_t rc_huge = fdit_darkroom_optical_v4_f32(
            img_a.f32(), 16, 16, nullptr, 0, 0, img_b.f32(), 16, 16, &t_huge, ws_big.p, wsb_v4, nullptr);
        std::vector<float> h_huge(16u * 16u * 3u);
        cudaMemcpy(h_huge.data(), img_b.p, h_huge.size() * sizeof(float), cudaMemcpyDeviceToHost);
        bool all_fin = true;
        for (float v : h_huge) if (!std::isfinite(v)) { all_fin = false; break; }
        chk(rc_huge == FDIT_OPT_OK && all_fin, "optical_v4 sigma=1e38f safe (0 UB, all outputs finite)");

        /* [P1-6] >64x downscale (4096 -> 16) rejected across Mitchell, MKS2021, and V4.1 */
        std::vector<uint8_t> dummy_u8(16u, 0u);
        std::vector<float> dummy_f(16u, 0.0f);
        chk(fdit_seedvr2_resize_mitchell_rgb8_to_f32(dummy_u8.data(), 4096, 16, dummy_f.data(), 16, 16, 1.0f, 1) == FDIT_OPT_ERR_ARG &&
            fdit_seedvr2_resize_mitchell_rgb8_to_f32(dummy_u8.data(), 16, 4096, dummy_f.data(), 16, 16, 1.0f, 1) == FDIT_OPT_ERR_ARG &&
            fdit_resize_mks2021_ws_bytes(4096, 16, 16, 16) == 0u &&
            fdit_resize_mks2021_linear_f32(img_a.f32(), 4096, 16, img_b.f32(), 16, 16, 1.0f, 0.01f, nullptr, 0u, nullptr) == FDIT_OPT_ERR_ARG &&
            fdit_darkroom_optical_v4_ws_bytes(4096, 16, 16, 16) == 0u &&
            fdit_darkroom_optical_v4_f32(img_a.f32(), 4096, 16, nullptr, 0, 0, img_b.f32(), 16, 16, nullptr, nullptr, 0u, nullptr) == FDIT_OPT_ERR_ARG,
            ">64x single-pass downscale (4096->16) rejected with FDIT_OPT_ERR_ARG");
    }
}

/* ---- 2. P5 Despiker (Isolated 1-px Emerald Spikes + 0% FP + Generalized Accent Guard) ---- */
static void test_p5_despiker() {
    std::printf("\n=== [2] P5 BFL VAE Firefly Despiker ===\n");
    const int W = 128, H = 128;
    const size_t n3 = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    /* Clean synthetic portrait scene: smooth gradient + sharp step edge + 1-px hairline + 5x5 vivid accents! */
    std::vector<float> clean(n3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i3 = static_cast<size_t>(y * W + x) * 3u;
            float r = 0.25f + 0.55f * (static_cast<float>(x) / W);
            float g = 0.22f + 0.45f * (static_cast<float>(y) / H);
            float b = 0.20f + 0.40f * (static_cast<float>(x + y) / (W + H));
            if (x >= 96 && y < 64) { r = 0.88f; g = 0.72f; b = 0.62f; } /* crisp skin step edge */
            if (y == 32) { r = 0.12f; g = 0.10f; b = 0.09f; }           /* 1-px thin dark hair */
            /* 5x5 vivid red lip, cyan neon, emerald maple, gold watch accents */
            if (x >= 16 && x < 21 && y >= 16 && y < 21) { r = 0.86f; g = 0.16f; b = 0.22f; }
            if (x >= 40 && x < 45 && y >= 16 && y < 21) { r = 0.06f; g = 0.84f; b = 0.92f; }
            if (x >= 64 && x < 69 && y >= 16 && y < 21) { r = 0.10f; g = 0.78f; b = 0.22f; }
            if (x >= 16 && x < 21 && y >= 80 && y < 85) { r = 0.92f; g = 0.76f; b = 0.12f; }
            clean[i3 + 0u] = r; clean[i3 + 1u] = g; clean[i3 + 2u] = b;
        }
    }

    DevBuf d_in, d_out;
    chk(d_in.alloc(n3 * sizeof(float)) && d_out.alloc(n3 * sizeof(float)), "alloc despike buffers");
    cudaMemcpy(d_in.p, clean.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);

    FditVaeDespikeConfig cfg{};
    fdit_vae_despike_default_config(&cfg);
    uint64_t hits_clean = 999u;
    chk(fdit_vae_despike_rgb_f32(d_in.f32(), d_out.f32(), W, H, &cfg, nullptr, 0, &hits_clean, nullptr) == FDIT_OPT_OK,
        "despike 8N clean run ok");
    std::vector<float> out(n3);
    cudaMemcpy(out.data(), d_out.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
    size_t diff_clean = 0u;
    for (size_t i = 0u; i < n3; ++i) if (out[i] != clean[i]) ++diff_clean;
    std::printf("    clean portrait+edges+accents: hits=%llu diff_floats=%zu\n",
                static_cast<unsigned long long>(hits_clean), diff_clean);
    chk(hits_clean == 0u && diff_clean == 0u, "despike 8N: 0.00000% FP on gradient/edge/hair/5x5 accents");

    /* Inject 40 isolated 1-px emerald spikes (20 BFL ch=51/29 [-1,+0.43,-0.18] + 20 pure green). */
    std::vector<float> spiky = clean;
    std::vector<std::pair<int, int>> pts;
    for (int k = 0; k < 40; ++k) {
        int sx = 10 + (k % 10) * 11;
        int sy = 44 + (k / 10) * 18;
        if (sx >= 15 && sx <= 22 && sy >= 79 && sy <= 86) sx += 15;
        pts.emplace_back(sx, sy);
        const size_t i3 = static_cast<size_t>(sy * W + sx) * 3u;
        if (k < 20) {
            spiky[i3 + 0u] = std::max(0.0f, spiky[i3 + 0u] - 0.25f);
            spiky[i3 + 1u] = std::min(1.0f, spiky[i3 + 1u] + 0.1075f);
            spiky[i3 + 2u] = std::max(0.0f, spiky[i3 + 2u] - 0.045f);
        } else {
            spiky[i3 + 1u] = std::min(1.0f, spiky[i3 + 1u] + 0.28f);
        }
    }
    cudaMemcpy(d_in.p, spiky.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
    uint64_t hits_sp = 0u;
    /* Exact in-place test! */
    chk(fdit_vae_despike_rgb_f32(d_in.f32(), d_in.f32(), W, H, &cfg, nullptr, 0, &hits_sp, nullptr) == FDIT_OPT_OK,
        "despike 8N in-place ok");
    cudaMemcpy(out.data(), d_in.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
    int fixed = 0;
    for (auto [sx, sy] : pts) {
        const size_t i3 = static_cast<size_t>(sy * W + sx) * 3u;
        const float err = std::fabs(out[i3 + 0u] - clean[i3 + 0u]) +
                          std::fabs(out[i3 + 1u] - clean[i3 + 1u]) +
                          std::fabs(out[i3 + 2u] - clean[i3 + 2u]);
        if (err < 0.04f) ++fixed;
    }
    std::printf("    spiky 8N in-place: fixed=%d/40 hits=%llu\n", fixed, static_cast<unsigned long long>(hits_sp));
    chk(fixed >= 39 && hits_sp == 40u, "despike 8N removes >=97.5% isolated spikes with 0 collateral hits");

    /* [P0-1] 2-px spike clump straddling x=31,32 (32x8 CTA boundary): in-place == out-of-place bit-exact! */
    {
        std::vector<float> clump = clean;
        for (int y = 4; y < H - 4; y += 8) {
            /* Slightly asymmetric 2-px emerald clump across CTA boundary (x=31 in CTA 0, x=32 in CTA 1)
             * plus vertical CTA boundary pair (y=7, y=8 at x=63, 64). */
            const size_t ia = static_cast<size_t>(y * W + 31) * 3u;
            const size_t ib = static_cast<size_t>(y * W + 32) * 3u;
            clump[ia + 0u] = 0.05f; clump[ia + 1u] = 0.96f; clump[ia + 2u] = 0.08f;
            clump[ib + 0u] = 0.08f; clump[ib + 1u] = 0.88f; clump[ib + 2u] = 0.10f;
            const size_t ic = static_cast<size_t>(y * W + 63) * 3u;
            const size_t id = static_cast<size_t>(y * W + 64) * 3u;
            clump[ic + 0u] = 0.90f; clump[ic + 1u] = 0.05f; clump[ic + 2u] = 0.90f;
            clump[id + 0u] = 0.85f; clump[id + 1u] = 0.08f; clump[id + 2u] = 0.85f;
        }
        const size_t ws8 = fdit_vae_despike_ws_bytes(W, H, FDIT_DESPIKE_ISOLATED_8N);
        DevBuf d_ws8, d_ip;
        chk(d_ws8.alloc(ws8) && d_ip.alloc(n3 * sizeof(float)), "alloc CTA-boundary clump test bufs");
        for (int ok_imp = 0; ok_imp <= 1; ++ok_imp) {
            FditVaeDespikeConfig cc{};
            fdit_vae_despike_default_config(&cc);
            cc.enable_oklab_impulse = ok_imp;
            cudaMemcpy(d_in.p, clump.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ip.p, clump.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
            chk(fdit_vae_despike_rgb_f32(d_in.f32(), d_out.f32(), W, H, &cc, nullptr, 0u, nullptr, nullptr) == FDIT_OPT_OK &&
                fdit_vae_despike_rgb_f32(d_ip.f32(), d_ip.f32(), W, H, &cc, d_ws8.p, ws8, nullptr, nullptr) == FDIT_OPT_OK,
                "despike 8N CTA-boundary clump runs ok");
            std::vector<float> h_oop(n3), h_ip(n3);
            cudaMemcpy(h_oop.data(), d_out.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_ip.data(), d_ip.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
            size_t bit_diffs = 0u;
            for (size_t i = 0u; i < n3; ++i) {
                if (std::memcmp(&h_oop[i], &h_ip[i], sizeof(float)) != 0) ++bit_diffs;
            }
            chk(bit_diffs == 0u,
                ok_imp ? "despike 8N (oklab_impulse=1) CTA-boundary clump in-place == out-of-place (0 diffs)"
                       : "despike 8N (oklab_impulse=0) CTA-boundary clump in-place == out-of-place (0 diffs)");
        }
    }

    /* Stage-0 V4 multi-pass mode: verify 5x5 vivid cyan/emerald/red/gold accents preserved! */
    cfg.mode = FDIT_DESPIKE_STAGE0_V4;
    const size_t ws_b = fdit_vae_despike_ws_bytes(W, H, FDIT_DESPIKE_STAGE0_V4);
    DevBuf d_ws;
    chk(d_ws.alloc(ws_b), "alloc stage0_v4 ws");
    cudaMemcpy(d_in.p, spiky.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
    uint64_t hits_s0 = 0u;
    chk(fdit_vae_despike_rgb_f32(d_in.f32(), d_out.f32(), W, H, &cfg, d_ws.p, ws_b, &hits_s0, nullptr) == FDIT_OPT_OK,
        "despike STAGE0_V4 ok");
    cudaMemcpy(out.data(), d_out.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
    int fixed_s0 = 0;
    for (auto [sx, sy] : pts) {
        const size_t i3 = static_cast<size_t>(sy * W + sx) * 3u;
        const float dgr = (out[i3 + 1u] - out[i3 + 0u]) - (clean[i3 + 1u] - clean[i3 + 0u]);
        if (std::fabs(dgr) < 0.04f) ++fixed_s0;
    }
    /* Check center of 5x5 cyan accent (42, 18) and emerald accent (66, 18) */
    const size_t cy_i = static_cast<size_t>(18 * W + 42) * 3u;
    const size_t em_i = static_cast<size_t>(18 * W + 66) * 3u;
    const float cy_err = std::fabs(out[cy_i+1] - clean[cy_i+1]) + std::fabs(out[cy_i+2] - clean[cy_i+2]);
    const float em_err = std::fabs(out[em_i+1] - clean[em_i+1]) + std::fabs(out[em_i+0] - clean[em_i+0]);
    std::printf("    STAGE0_V4: fixed=%d/40 cyan_5x5_err=%.5f emerald_5x5_err=%.5f\n", fixed_s0, cy_err, em_err);
    chk(fixed_s0 >= 38 && cy_err < 0.005f && em_err < 0.005f,
        "despike STAGE0_V4 kills spikes & preserves 5x5 vivid cyan/emerald accents");
}

/* ---- 3. P5 TPDF Dithering (Strip-Invariance + Unbiased Expectation + NaN/Inf) ---- */
static void test_p5_tpdf() {
    std::printf("\n=== [3] P5 TPDF 8-Bit Quantization Dithering ===\n");
    const int W = 256, H = 128;
    const size_t n3 = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    std::vector<float> img(n3);
    const float target_v = 12.37f / 255.0f;
    for (size_t i = 0u; i < n3; ++i) img[i] = target_v;
    DevBuf d_in, d_full, d_s0, d_s1;
    chk(d_in.alloc(n3 * sizeof(float)) && d_full.alloc(n3) && d_s0.alloc(n3 / 2u) && d_s1.alloc(n3 / 2u),
        "alloc tpdf buffers");
    cudaMemcpy(d_in.p, img.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);

    for (int mode : {FDIT_DITHER_TPDF_PHILOX, FDIT_DITHER_TPDF_IGN}) {
        chk(fdit_quantize_rgb_f32_to_u8_tpdf(d_in.f32(), d_full.u8(), W, H, 0, 0, 0, 777u, mode, nullptr) == FDIT_OPT_OK,
            mode == 0 ? "tpdf philox full ok" : "tpdf ign full ok");
        chk(fdit_quantize_rgb_f32_to_u8_tpdf(d_in.f32(), d_s0.u8(), W, H / 2, 0, 0, 0, 777u, mode, nullptr) == FDIT_OPT_OK,
            "tpdf strip0 ok");
        chk(fdit_quantize_rgb_f32_to_u8_tpdf(d_in.f32() + n3 / 2u, d_s1.u8(), W, H / 2, 0, 0, H / 2, 777u, mode, nullptr) == FDIT_OPT_OK,
            "tpdf strip1 ok");
        cudaDeviceSynchronize();
        std::vector<uint8_t> hf(n3), h0(n3 / 2u), h1(n3 / 2u);
        cudaMemcpy(hf.data(), d_full.p, n3, cudaMemcpyDeviceToHost);
        cudaMemcpy(h0.data(), d_s0.p, n3 / 2u, cudaMemcpyDeviceToHost);
        cudaMemcpy(h1.data(), d_s1.p, n3 / 2u, cudaMemcpyDeviceToHost);
        const bool exact = (std::memcmp(hf.data(), h0.data(), n3 / 2u) == 0) &&
                           (std::memcmp(hf.data() + n3 / 2u, h1.data(), n3 / 2u) == 0);
        double mean = 0.0;
        for (uint8_t v : hf) mean += v;
        mean /= static_cast<double>(n3);
        std::printf("    mode=%d strip_exact=%d mean=%.4f (expected 12.3700)\n", mode, exact ? 1 : 0, mean);
        chk(exact && std::fabs(mean - 12.37) < 0.06, "tpdf 0-seam across strips & unbiased expectation");
    }

    /* Endpoints & non-finite safety */
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    float edges[12] = {0.0f, 1.0f, qnan, -pinf, pinf, -0.5f, 1.5f, 0.0f, 1.0f, 0.0f, 1.0f, 0.5f};
    cudaMemcpy(d_in.p, edges, sizeof(edges), cudaMemcpyHostToDevice);
    chk(fdit_quantize_rgb_f32_to_u8_tpdf(d_in.f32(), d_full.u8(), 4, 1, 1, 0, 0, 42u, FDIT_DITHER_TPDF_PHILOX, nullptr) == FDIT_OPT_OK,
        "tpdf edge values ok");
    uint8_t eo[12] = {};
    cudaMemcpy(eo, d_full.p, 12, cudaMemcpyDeviceToHost);
    chk(eo[0] == 0 && eo[1] == 255 && eo[2] == 0 && eo[3] == 0 && eo[4] == 255 && eo[5] == 0 && eo[6] == 255,
        "tpdf exact 0/255 endpoints & NaN/-Inf->0, +Inf->255");
}

/* ---- 4. P6 SeedVR2 Knob Fixes + Clamped Mitchell-Netravali + Latent Soft-Knee ---- */
static void test_p6_seedvr2() {
    std::printf("\n=== [4] P6 SeedVR2 Exact 0.0f Knobs, Clamped Mitchell & Soft-Knee ===\n");
    FditSeedVr2UpscaleParams p{};
    fdit_seedvr2_upscale_default_params(&p);
    float ns = -1.f, lw = -1.f;
    chk(fdit_seedvr2_resolve_upscale_knobs(&p, &ns, &lw) == FDIT_OPT_OK && ns == 1.0f && std::fabs(lw - 0.8f) < 1e-6f,
        "default_params resolves to noise_scale=1.0, lab_lum_weight=0.8");

    p.noise_scale = 0.0f;
    p.lab_lum_weight = 0.0f;
    chk(fdit_seedvr2_resolve_upscale_knobs(&p, &ns, &lw) == FDIT_OPT_OK && ns == 0.0f && lw == 0.0f,
        "exact noise_scale==0.0f & lab_lum_weight==0.0f honored (NOT blocked!)");

    p.noise_scale = -1.0f;
    p.lab_lum_weight = -1.0f;
    chk(fdit_seedvr2_resolve_upscale_knobs(&p, &ns, &lw) == FDIT_OPT_OK && ns == 1.0f && std::fabs(lw - 0.8f) < 1e-6f,
        "negative sentinel -1.0f still maps to defaults 1.0f / 0.8f");

    /* Direct color_fix LAB test with lab_lum_weight == 0.0f vs 1.0f (matched mean, distinct variance
     * so Wavelet low-freq transfer leaves variance intact and LAB quantile match isolates lw!). */
    const int cw = 32, ch = 32;
    const size_t cp = static_cast<size_t>(cw * ch);
    std::vector<float> content(3u * cp), style(3u * cp), out0(3u * cp), out1(3u * cp);
    for (int y = 0; y < ch; ++y) {
        for (int x = 0; x < cw; ++x) {
            const size_t i = static_cast<size_t>(y * cw + x);
            const float vc = ((x & 1) == 0) ? -0.75f : -0.05f; /* high HF spread = 0.70, mean = -0.40 */
            const float vs = ((x & 1) == 0) ? -0.44f : -0.36f; /* tight HF spread = 0.08, mean = -0.40 */
            for (int c = 0; c < 3; ++c) {
                content[static_cast<size_t>(c) * cp + i] = vc;
                style[static_cast<size_t>(c) * cp + i] = vs;
            }
        }
    }
    chk(fdit_seedvr2_color_fix_f32(content.data(), style.data(), ch, cw, FDIT_SVR2_COLOR_LAB, 0.0f, out0.data(), nullptr) == FDIT_SVR2_OK,
        "color_fix LAB accepts exact lab_lum_weight=0.0f");
    chk(fdit_seedvr2_color_fix_f32(content.data(), style.data(), ch, cw, FDIT_SVR2_COLOR_LAB, 1.0f, out1.data(), nullptr) == FDIT_SVR2_OK,
        "color_fix LAB lab_lum_weight=1.0f ok");
    const float sp0 = std::fabs(out0[1] - out0[0]);
    const float sp1 = std::fabs(out1[1] - out1[0]);
    std::printf("    color_fix LAB spread: lw=0.0 -> %.4f (style 0.08), lw=1.0 -> %.4f (content 0.70)\n", sp0, sp1);
    chk(sp0 < 0.14f && sp1 > 0.45f,
        "color_fix LAB lw=0.0f performs full luminance transfer (distinct from lw=1.0f)");

    /* OptConfig setter/getter roundtrip */
    FditSeedvr2OptConfig oc{}, got{};
    fdit_seedvr2_opt_default_config(&oc);
    oc.input_noise_scale = 0.05f;
    oc.latent_noise_scale = 0.08f;
    oc.latent_soft_knee_sigma = 5.0f;
    chk(fdit_seedvr2_set_default_opt_config(&oc) == FDIT_OPT_OK &&
        fdit_seedvr2_get_default_opt_config(&got) == FDIT_OPT_OK &&
        got.input_noise_scale == 0.05f && got.latent_noise_scale == 0.08f && got.latent_soft_knee_sigma == 5.0f,
        "seedvr2 opt_config roundtrip ok");
    fdit_seedvr2_set_default_opt_config(nullptr); /* reset to clean defaults */

    /* Clamped Mitchell-Netravali: constant preservation + hard step 0 overshoot + AA downscale */
    std::vector<uint8_t> step_u8(32u * 32u * 3u);
    for (int y = 0; y < 32; ++y)
        for (int x = 0; x < 32; ++x)
            for (int c = 0; c < 3; ++c)
                step_u8[static_cast<size_t>((y * 32 + x) * 3 + c)] = (x < 16) ? 20u : 230u;
    std::vector<float> up_f32(3u * 96u * 96u);
    chk(fdit_seedvr2_resize_mitchell_rgb8_to_f32(step_u8.data(), 32, 32, up_f32.data(), 96, 96, 1.0f, 1) == FDIT_OPT_OK,
        "mitchell upsample 32->96 ok");
    float mn = 10.f, mx = -10.f;
    for (float v : up_f32) { mn = std::min(mn, v); mx = std::max(mx, v); }
    chk(mn >= (20.0f / 255.0f) - 1e-5f && mx <= (230.0f / 255.0f) + 1e-5f,
        "mitchell AR=1.0 zero overshoot past [20/255, 230/255] on hard step edge");

    /* AA 4x downscale of Nyquist checkerboard */
    std::vector<uint8_t> chk_u8(128u * 128u * 3u);
    for (int y = 0; y < 128; ++y)
        for (int x = 0; x < 128; ++x)
            for (int c = 0; c < 3; ++c)
                chk_u8[static_cast<size_t>((y * 128 + x) * 3 + c)] = ((x + y) & 1) ? 240u : 20u;
    std::vector<float> dn_f32(3u * 32u * 32u);
    chk(fdit_seedvr2_resize_mitchell_rgb8_to_f32(chk_u8.data(), 128, 128, dn_f32.data(), 32, 32, 0.85f, 0) == FDIT_OPT_OK,
        "mitchell AA downsample 128->32 ok");
    float dn_min = 1.f, dn_max = 0.f;
    for (int y = 4; y < 28; ++y)
        for (int x = 4; x < 28; ++x) {
            const float v = dn_f32[static_cast<size_t>(y * 32 + x)];
            dn_min = std::min(dn_min, v); dn_max = std::max(dn_max, v);
        }
    std::printf("    mitchell 4x AA checkerboard interior range=[%.4f, %.4f]\n", dn_min, dn_max);
    chk((dn_max - dn_min) < 0.08f, "mitchell scaled support radius properly anti-aliases 4x downscale");

    /* Latent soft-knee: exact 0 change in [-t, +t], smooth spike clamp, CPU == GPU */
    const int C = 4, lh = 32, lw_ = 32;
    const size_t ln = static_cast<size_t>(C * lh * lw_);
    uint64_t rs = 12345ULL;
    std::vector<float> lh_vec(ln);
    for (size_t i = 0u; i < ln; ++i) lh_vec[i] = std::min(std::max(rng_gauss(rs), -2.5f), 2.5f);
    lh_vec[10] = 25.0f;
    lh_vec[20] = -30.0f;
    std::vector<float> l_orig = lh_vec;
    DevBuf d_lat;
    chk(d_lat.alloc(ln * sizeof(float)), "alloc latent buf");
    cudaMemcpy(d_lat.p, lh_vec.data(), ln * sizeof(float), cudaMemcpyHostToDevice);

    chk(fdit_seedvr2_latent_soft_knee_f32(lh_vec.data(), C, lh, lw_, 5.0f, 1.0f, 0, nullptr) == FDIT_OPT_OK,
        "soft_knee host ok");
    chk(fdit_seedvr2_latent_soft_knee_f32(d_lat.f32(), C, lh, lw_, 5.0f, 1.0f, 1, nullptr) == FDIT_OPT_OK,
        "soft_knee device ok");
    std::vector<float> lg_vec(ln);
    cudaMemcpy(lg_vec.data(), d_lat.p, ln * sizeof(float), cudaMemcpyDeviceToHost);
    size_t inside_changed = 0u;
    float max_cg_diff = 0.0f;
    for (size_t i = 0u; i < ln; ++i) {
        max_cg_diff = std::max(max_cg_diff, std::fabs(lh_vec[i] - lg_vec[i]));
        if (i != 10u && i != 20u && lh_vec[i] != l_orig[i]) ++inside_changed;
    }
    std::printf("    soft_knee: inside_changed=%zu spike+25->%.3f spike-30->%.3f cpu_gpu_diff=%.2e\n",
                inside_changed, lh_vec[10], lh_vec[20], max_cg_diff);
    chk(inside_changed == 0u && lh_vec[10] > 5.0f && lh_vec[10] < 11.0f && lh_vec[20] < -5.0f && max_cg_diff < 1e-5f,
        "soft_knee exact 0 change in [-t,+t], compresses outliers smoothly, CPU==GPU");

    /* [P1-3] Extreme knee_width_sigma=1e38f with rms=10.0f & +-Inf -> 0 NaN/Inf on CPU & GPU! */
    {
        const float pinf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> ext_h(64u, 10.0f);
        ext_h[0] = 500.0f;
        ext_h[1] = -500.0f;
        ext_h[2] = pinf;
        ext_h[3] = -pinf;
        ext_h[4] = qnan;
        std::vector<float> ext_g_in = ext_h;
        DevBuf d_ext;
        chk(d_ext.alloc(ext_h.size() * sizeof(float)), "alloc soft_knee extreme buf");
        cudaMemcpy(d_ext.p, ext_g_in.data(), ext_g_in.size() * sizeof(float), cudaMemcpyHostToDevice);
        chk(fdit_seedvr2_latent_soft_knee_f32(ext_h.data(), 1, 8, 8, 5.0f, 1e38f, 0, nullptr) == FDIT_OPT_OK &&
            fdit_seedvr2_latent_soft_knee_f32(d_ext.f32(), 1, 8, 8, 5.0f, 1e38f, 1, nullptr) == FDIT_OPT_OK,
            "soft_knee knee_width_sigma=1e38f calls ok");
        std::vector<float> ext_g(64u);
        cudaMemcpy(ext_g.data(), d_ext.p, ext_g.size() * sizeof(float), cudaMemcpyDeviceToHost);
        size_t bad_h = 0u, bad_g = 0u, diff_hg = 0u;
        for (size_t i = 0u; i < 64u; ++i) {
            if (!std::isfinite(ext_h[i])) ++bad_h;
            if (!std::isfinite(ext_g[i])) ++bad_g;
            if (ext_h[i] != ext_g[i]) ++diff_hg;
        }
        chk(bad_h == 0u && bad_g == 0u && diff_hg == 0u && ext_h[0] == 500.0f && ext_h[1] == -500.0f && ext_h[4] == 0.0f,
            "soft_knee knee_width_sigma=1e38f, rms~10 & +-Inf/NaN produces 0 NaN/Inf (CPU==GPU)");
    }
}

/* ---- 5. P7 V4.1 Fix #1: Ivory Cross-Hatch Linen Weave vs Dark Bokeh Worms ---- */
static void test_p7_weave_vs_bokeh() {
    std::printf("\n=== [5] P7 V4.1 Fix #1: Orthogonal Linen Weave vs Smooth Dark Bokeh Worms ===\n");
    const int W = 256, H = 256;
    const size_t n = static_cast<size_t>(W * H);
    const size_t n3 = n * 3u;

    /* Case A: Bright orthogonal ivory cross-hatch linen (period 4px, subtle amplitude 0.032 Oklab L*) */
    std::vector<float> linen(n3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float wx = std::sin(2.0f * 3.14159265f * static_cast<float>(x) / 4.0f);
            const float wy = std::sin(2.0f * 3.14159265f * static_cast<float>(y) / 4.0f);
            const float L = 0.84f + 0.030f * (wx + wy);
            float r, g, b;
            oklab_to_lin(L, 0.002f, 0.014f, r, g, b);
            const size_t i3 = static_cast<size_t>(y * W + x) * 3u;
            linen[i3 + 0u] = r; linen[i3 + 1u] = g; linen[i3 + 2u] = b;
        }
    }
    FditOpticalRubric rub_lin_in{}, rub_lin_out{};
    fdit_optical_rubric_eval_rgb_f32(linen.data(), W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &rub_lin_in);

    DevBuf d_in, d_out, d_ws;
    const size_t wsb = fdit_darkroom_optical_v4_ws_bytes(W, H, W, H);
    chk(d_in.alloc(n3 * sizeof(float)) && d_out.alloc(n3 * sizeof(float)) && d_ws.alloc(wsb), "alloc weave bufs");
    cudaMemcpy(d_in.p, linen.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);

    FditOpticalV4Config cfg{};
    fdit_optical_v4_default_config(&cfg, FDIT_OPT_PRESET_V3_FAST);
    cfg.enable_rl = 0;
    cfg.enable_3dpop = 0;
    cfg.enable_bayer_noise = 0;
    cfg.highlight_shoulder_enable = 0;
    chk(fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_out.f32(), W, H, &cfg, d_ws.p, wsb, nullptr) == FDIT_OPT_OK,
        "optical_v4 on ivory cross-hatch linen ok");
    std::vector<float> linen_out(n3);
    cudaMemcpy(linen_out.data(), d_out.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
    fdit_optical_rubric_eval_rgb_f32(linen_out.data(), W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &rub_lin_out);
    const double keep_ratio = rub_lin_out.weave_hf_energy / std::max(rub_lin_in.weave_hf_energy, 1e-9);
    std::printf("    ivory cross-hatch linen: weave_hf %.5f -> %.5f (retained %.1f%%)\n",
                rub_lin_in.weave_hf_energy, rub_lin_out.weave_hf_energy, 100.0 * keep_ratio);
    chk(keep_ratio >= 0.85, "orthogonal ivory cross-hatch linen retains >= 85% HF weave energy");

    /* Case B: Smooth dark bokeh (L=0.16) with 2-4 px isotropic worms + tiny fine floor */
    uint64_t rs = 2026ULL;
    std::vector<float> worm(n), fine(n);
    for (size_t i = 0u; i < n; ++i) {
        worm[i] = rng_gauss(rs);
        fine[i] = rng_gauss(rs) * 0.003f;
    }
    host_blur_2d(worm, W, H, 2.0f); /* 2-4 px correlated isotropic diffusion worms! */
    double wvar = 0.0;
    for (float v : worm) wvar += static_cast<double>(v) * v;
    const float wscale = 0.016f / static_cast<float>(std::sqrt(wvar / static_cast<double>(n)));
    std::vector<float> bokeh(n3);
    for (size_t i = 0u; i < n; ++i) {
        const float L = std::min(std::max(0.16f + worm[i] * wscale + fine[i], 0.02f), 0.45f);
        float r, g, b;
        oklab_to_lin(L, -0.002f, -0.003f, r, g, b);
        bokeh[i * 3u + 0u] = r; bokeh[i * 3u + 1u] = g; bokeh[i * 3u + 2u] = b;
    }
    FditOpticalRubric rub_bk_in{}, rub_bk_out{};
    fdit_optical_rubric_eval_rgb_f32(bokeh.data(), W, H, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &rub_bk_in);
    cudaMemcpy(d_in.p, bokeh.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
    cfg.enable_bayer_noise = 1; /* realistic 1-px Bayer shot noise restores crisp optical fine/clump ratio! */
    chk(fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_out.f32(), W, H, &cfg, d_ws.p, wsb, nullptr) == FDIT_OPT_OK,
        "optical_v4 on dark bokeh worms ok");
    std::vector<float> bokeh_out(n3);
    cudaMemcpy(bokeh_out.data(), d_out.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
    fdit_optical_rubric_eval_rgb_f32(bokeh_out.data(), W, H, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &rub_bk_out);
    const double cf_drop = 1.0 - (rub_bk_out.clump_fine_ratio / std::max(rub_bk_in.clump_fine_ratio, 1e-9));
    const double rms_drop = 1.0 - (rub_bk_out.flat_rms / std::max(rub_bk_in.flat_rms, 1e-9));
    std::printf("    dark bokeh worms: clump/fine %.3f -> %.3f (drop %.1f%%), flat_rms %.5f -> %.5f (drop %.1f%%)\n",
                rub_bk_in.clump_fine_ratio, rub_bk_out.clump_fine_ratio, 100.0 * cf_drop,
                rub_bk_in.flat_rms, rub_bk_out.flat_rms, 100.0 * rms_drop);
    chk(cf_drop >= 0.50 && rms_drop >= 0.40, "dark bokeh 2-4px worms drop clump/fine by >= 50%");
}

/* ---- 6. P7 V4.1 Fix #2: Gamut-Safe Oklab Projection & Soft Highlight Shoulder ---- */
static void test_p7_gamut_safe_and_shoulder() {
    std::printf("\n=== [6] P7 V4.1 Fix #2: Gamut-Safe Oklab Projection & Highlight Shoulder ===\n");
    const int W = 128, H = 128;
    const size_t n3 = static_cast<size_t>(W * H * 3);
    /* Saturated neon-red backlit hair & electric-blue neon step edges */
    std::vector<float> neon(n3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i3 = static_cast<size_t>(y * W + x) * 3u;
            if (y < H / 2) {
                /* Saturated red backlit rim -> dark shadow */
                if (x < W / 2) { neon[i3]=0.96f; neon[i3+1]=0.01f; neon[i3+2]=0.015f; }
                else           { neon[i3]=0.015f; neon[i3+1]=0.015f; neon[i3+2]=0.015f; }
            } else {
                /* Electric blue neon -> pure white highlight */
                if (x < W / 2) { neon[i3]=0.01f; neon[i3+1]=0.04f; neon[i3+2]=0.98f; }
                else           { neon[i3]=1.00f; neon[i3+1]=1.00f; neon[i3+2]=1.00f; }
            }
        }
    }
    DevBuf d_in, d_out;
    chk(d_in.alloc(n3 * sizeof(float)) && d_out.alloc(n3 * sizeof(float)), "alloc neon bufs");
    cudaMemcpy(d_in.p, neon.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);

    /* MKS2021 128->92 downsample on extreme saturated step edges */
    DevBuf d_dn;
    chk(d_dn.alloc(92u * 92u * 3u * sizeof(float)), "alloc dn buf");
    chk(fdit_resize_mks2021_linear_f32(d_in.f32(), W, H, d_dn.f32(), 92, 92, 1.0f, 0.014f, nullptr, 0, nullptr) == FDIT_OPT_OK,
        "mks2021 on saturated neon edges ok");
    std::vector<float> dn(92u * 92u * 3u);
    cudaMemcpy(dn.data(), d_dn.p, dn.size() * sizeof(float), cudaMemcpyDeviceToHost);
    int bad_px = 0, dark_red_fringe = 0;
    for (int y = 0; y < 92; ++y) {
        for (int x = 0; x < 92; ++x) {
            const size_t i3 = static_cast<size_t>((y * 92 + x) * 3);
            const float r = dn[i3], g = dn[i3+1], b = dn[i3+2];
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) ||
                r < 0.0f || g < 0.0f || b < 0.0f || r > 1.0f || g > 1.0f || b > 1.0f) {
                ++bad_px;
            }
            /* Dark side of red step edge: must NOT have neon-red fringe (r > 0.12 while g==0,b==0) */
            if (y < 42 && x > 48 && r > 0.08f && g < 0.005f) ++dark_red_fringe;
        }
    }
    chk(bad_px == 0 && dark_red_fringe == 0,
        "gamut-safe MKS2021: 0 negative/clipped/NaN pixels & 0 neon-red dark fringes");

    /* Full V4.1 pipeline with soft highlight shoulder ON */
    FditOpticalV4Config cfg{};
    fdit_optical_v4_default_config(&cfg, FDIT_OPT_PRESET_V3_FAST);
    cfg.enable_bayer_noise = 0;
    cfg.highlight_shoulder_enable = 1;
    cfg.highlight_shoulder_knee = 0.90f;
    chk(fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_out.f32(), W, H, &cfg, nullptr, 0, nullptr) == FDIT_OPT_OK,
        "optical_v4 gamut-safe + shoulder ok");
    std::vector<float> out(n3);
    cudaMemcpy(out.data(), d_out.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
    int bad_v4 = 0;
    float max_rgb = 0.0f;
    for (float v : out) {
        if (!std::isfinite(v) || v < 0.0f || v > 1.0f) ++bad_v4;
        max_rgb = std::max(max_rgb, v);
    }
    const size_t wh_i = static_cast<size_t>((100 * W + 100) * 3);
    std::printf("    neon+white V4.1: bad_px=%d white_1.0->%.4f max_rgb=%.4f\n", bad_v4, out[wh_i], max_rgb);
    chk(bad_v4 == 0 && out[wh_i] < 0.985f && out[wh_i] > 0.96f,
        "gamut-safe V4.1 + soft highlight shoulder: 0 out-of-gamut px, Y=1.0 rolls softly to ~0.976");
}

/* ---- 7. P7 V4.1 Fix #3: w_skin Mode Gate (OFF / AUTO_WB / FACE_ROI) ---- */
static void test_p7_skin_modes() {
    std::printf("\n=== [7] P7 V4.1 Fix #3: Skin Mask Modes (OFF / AUTO_WB / FACE_ROI) ===\n");
    const int W = 128, H = 128;
    const size_t n3 = static_cast<size_t>(W * H * 3);
    auto make_solid_srgb = [&](uint8_t R, uint8_t G, uint8_t B) {
        std::vector<float> v(n3);
        const float r = srgb_to_lin(R / 255.0f), g = srgb_to_lin(G / 255.0f), b = srgb_to_lin(B / 255.0f);
        for (size_t i = 0u; i < n3; i += 3u) { v[i] = r; v[i+1] = g; v[i+2] = b; }
        return v;
    };
    auto yellow_wall = make_solid_srgb(230, 205, 135);
    auto camel_coat  = make_solid_srgb(193, 154, 107);
    std::vector<float> sunset(n3);
    for (int y = 0; y < H; ++y) {
        const float t = static_cast<float>(y) / H;
        const float r = srgb_to_lin((245.f * (1.f - t) + 225.f * t) / 255.f);
        const float g = srgb_to_lin((182.f * (1.f - t) + 140.f * t) / 255.f);
        const float b = srgb_to_lin(( 95.f * (1.f - t) +  72.f * t) / 255.f);
        for (int x = 0; x < W; ++x) {
            const size_t i3 = static_cast<size_t>((y * W + x) * 3);
            sunset[i3] = r; sunset[i3+1] = g; sunset[i3+2] = b;
        }
    }
    FditOpticalRubric ry{}, rc{}, rs{};
    fdit_optical_rubric_eval_rgb_f32(yellow_wall.data(), W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &ry);
    fdit_optical_rubric_eval_rgb_f32(camel_coat.data(),  W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &rc);
    fdit_optical_rubric_eval_rgb_f32(sunset.data(),      W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &rs);
    std::printf("    AUTO_WB skin_mask_frac: yellow_wall=%.4f camel_coat=%.4f sunset=%.4f\n",
                ry.skin_mask_frac, rc.skin_mask_frac, rs.skin_mask_frac);
    chk(ry.skin_mask_frac < 0.05 && rc.skin_mask_frac < 0.05 && rs.skin_mask_frac < 0.05,
        "AUTO_WB rejects yellow wall, camel coat (1.23 rad), & warm sunset (< 5% skin frac)");

    /* Mixed frame: neutral gray studio + real peach skin patch (32x32 = 6.25% area) */
    auto portrait = make_solid_srgb(132, 132, 132);
    const float sr = srgb_to_lin(228 / 255.f), sg = srgb_to_lin(186 / 255.f), sb = srgb_to_lin(162 / 255.f);
    for (int y = 48; y < 80; ++y)
        for (int x = 48; x < 80; ++x) {
            const size_t i3 = static_cast<size_t>((y * W + x) * 3);
            portrait[i3] = sr; portrait[i3+1] = sg; portrait[i3+2] = sb;
        }
    FditOpticalRubric rp_off{}, rp_wb{}, rp_roi{};
    fdit_optical_rubric_eval_rgb_f32(portrait.data(), W, H, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &rp_off);
    fdit_optical_rubric_eval_rgb_f32(portrait.data(), W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &rp_wb);
    FditFaceRoi roi{48.0f, 48.0f, 80.0f, 80.0f, 1.0f, /*is_box=*/1};
    fdit_optical_rubric_eval_rgb_f32(portrait.data(), W, H, 0, nullptr, FDIT_SKIN_FACE_ROI, &roi, 1, &rp_roi);
    std::printf("    portrait patch (6.25%%): OFF=%.4f AUTO_WB=%.4f FACE_ROI=%.4f\n",
                rp_off.skin_mask_frac, rp_wb.skin_mask_frac, rp_roi.skin_mask_frac);
    chk(rp_off.skin_mask_frac == 0.0, "FDIT_SKIN_OFF gives exact 0.0% skin mask");
    chk(rp_wb.skin_mask_frac > 0.045 && rp_wb.skin_mask_frac < 0.08,
        "FDIT_SKIN_AUTO_WB detects genuine peach skin patch accurately");
    chk(std::fabs(rp_roi.skin_mask_frac - (32.0 * 32.0 / (W * H))) < 0.015,
        "FDIT_SKIN_FACE_ROI matches supplied ROI box cleanly");
}

/* ---- 8. P7 MKS2021 Constant Preservation & Anti-Ringing Step Edge ---- */
static void test_p7_mks2021() {
    std::printf("\n=== [8] P7 MKS2021 Constant Preservation & Anti-Ringing ===\n");
    const int iw = 180, ih = 180, ow = 128, oh = 128;
    std::vector<float> cimg(static_cast<size_t>(iw * ih * 3));
    for (size_t i = 0u; i < cimg.size(); i += 3u) {
        cimg[i] = 0.371234f; cimg[i+1] = 0.618034f; cimg[i+2] = 0.242536f;
    }
    DevBuf d_in, d_out, d_ws;
    const size_t wsb = fdit_resize_mks2021_ws_bytes(iw, ih, ow, oh);
    chk(d_in.alloc(cimg.size() * sizeof(float)) && d_out.alloc(static_cast<size_t>(ow * oh * 3) * sizeof(float)) &&
        d_ws.alloc(wsb), "alloc mks2021 bufs");
    cudaMemcpy(d_in.p, cimg.data(), cimg.size() * sizeof(float), cudaMemcpyHostToDevice);
    chk(fdit_resize_mks2021_linear_f32(d_in.f32(), iw, ih, d_out.f32(), ow, oh, 1.0f, 0.014f, d_ws.p, wsb, nullptr) == FDIT_OPT_OK,
        "mks2021 constant ok");
    std::vector<float> out(static_cast<size_t>(ow * oh * 3));
    cudaMemcpy(out.data(), d_out.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_e = 0.0f;
    for (size_t i = 0u; i < out.size(); i += 3u) {
        max_e = std::max(max_e, std::fabs(out[i]   - 0.371234f));
        max_e = std::max(max_e, std::fabs(out[i+1] - 0.618034f));
        max_e = std::max(max_e, std::fabs(out[i+2] - 0.242536f));
    }
    std::printf("    mks2021 constant max_err=%.2e\n", max_e);
    chk(max_e < 1e-6f, "mks2021 constant image preservation max_err < 1e-6");

    /* Hard step edge 0.1 -> 0.9 with strict ar_overshoot=0.0f */
    for (int y = 0; y < ih; ++y)
        for (int x = 0; x < iw; ++x) {
            const float v = (x < iw / 2) ? 0.1f : 0.9f;
            const size_t i3 = static_cast<size_t>((y * iw + x) * 3);
            cimg[i3] = cimg[i3+1] = cimg[i3+2] = v;
        }
    cudaMemcpy(d_in.p, cimg.data(), cimg.size() * sizeof(float), cudaMemcpyHostToDevice);
    chk(fdit_resize_mks2021_linear_f32(d_in.f32(), iw, ih, d_out.f32(), ow, oh, 1.0f, 0.0f, d_ws.p, wsb, nullptr) == FDIT_OPT_OK,
        "mks2021 strict AR=1, oversh=0 ok");
    cudaMemcpy(out.data(), d_out.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float mn = 10.f, mx = -10.f;
    for (float v : out) { mn = std::min(mn, v); mx = std::max(mx, v); }
    chk(mn >= 0.1f - 1e-5f && mx <= 0.9f + 1e-5f, "mks2021 hard step zero ringing beyond clamp");
}

/* ---- 9. P7 Damped Linear RL: ESF Narrowing + Contrast-Proportional Halo + Exact Hue ---- */
static void test_p7_rl_deconv() {
    std::printf("\n=== [9] P7 V4.1 Fix #4: Damped Linear RL, Halo Clamp & Hue Lock ===\n");
    const int W = 128, H = 128;
    const size_t n = static_cast<size_t>(W * H);
    std::vector<float> prof(n);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            prof[static_cast<size_t>(y * W + x)] = (x < W / 2) ? 0.18f : 0.68f;
    host_blur_2d(prof, W, H, 1.2f); /* synthetic sigma=1.2 Gaussian step edge! */

    /* Give the step edge a constant chromaticity (warm peach tint in-gamut!) */
    std::vector<float> img(n * 3u);
    std::vector<float> L_in(n), hue_in(n);
    for (size_t i = 0u; i < n; ++i) {
        const float yv = prof[i];
        const float r = yv * 1.15f, g = yv * 0.96f, b = yv * 0.84f;
        img[i*3] = r; img[i*3+1] = g; img[i*3+2] = b;
        const OkLab ok = lin_to_oklab(r, g, b);
        L_in[i] = ok.L;
        hue_in[i] = std::atan2(ok.b, ok.a);
    }
    FditOpticalRubric rin{}, rout{};
    fdit_optical_rubric_eval_rgb_f32(img.data(), W, H, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &rin);

    DevBuf d_in, d_out;
    chk(d_in.alloc(n * 3u * sizeof(float)) && d_out.alloc(n * 3u * sizeof(float)), "alloc rl bufs");
    cudaMemcpy(d_in.p, img.data(), n * 3u * sizeof(float), cudaMemcpyHostToDevice);

    FditOpticalV4Config cfg{};
    fdit_optical_v4_default_config(&cfg, FDIT_OPT_PRESET_V3_FAST);
    cfg.enable_despike = 0;
    cfg.enable_wavelet_denoise = 0;
    cfg.enable_chroma_filter = 0;
    cfg.enable_3dpop = 0;
    cfg.enable_bayer_noise = 0;
    cfg.highlight_shoulder_enable = 0;
    cfg.skin_mode = FDIT_SKIN_OFF;
    cfg.rl_iters = 4;
    cfg.rl_sigma = 0.72f;
    chk(fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_out.f32(), W, H, &cfg, nullptr, 0, nullptr) == FDIT_OPT_OK,
        "rl deconv ok");
    std::vector<float> out(n * 3u);
    cudaMemcpy(out.data(), d_out.p, n * 3u * sizeof(float), cudaMemcpyDeviceToHost);
    fdit_optical_rubric_eval_rgb_f32(out.data(), W, H, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &rout);

    float max_halo_excess = 0.0f;
    float max_hue_err = 0.0f;
    for (int y = 1; y + 1 < H; ++y) {
        for (int x = 1; x + 1 < W; ++x) {
            const size_t i = static_cast<size_t>(y * W + x);
            float lo = L_in[i], hi = L_in[i];
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const float v = L_in[static_cast<size_t>((y + dy) * W + (x + dx))];
                    lo = std::min(lo, v); hi = std::max(hi, v);
                }
            const float lim = std::min(cfg.rl_halo_cap, cfg.rl_halo_span_frac * (hi - lo));
            const OkLab oko = lin_to_oklab(out[i*3], out[i*3+1], out[i*3+2]);
            const float ov = std::max(0.0f, std::max(oko.L - hi, lo - oko.L));
            max_halo_excess = std::max(max_halo_excess, ov - lim);
            if (std::hypot(oko.a, oko.b) > 0.008f) {
                float dh = std::fabs(std::atan2(oko.b, oko.a) - hue_in[i]);
                if (dh > 3.14159265f) dh = 6.2831853f - dh;
                max_hue_err = std::max(max_hue_err, dh);
            }
        }
    }
    std::printf("    RL sigma=1.2 edge: ESF_med %.2f -> %.2f px | max_halo_excess=%.2e | max_hue_err=%.2e rad\n",
                rin.esf_10_90_med_px, rout.esf_10_90_med_px, max_halo_excess, max_hue_err);
    chk(rout.esf_10_90_med_px > 0.0 && rout.esf_10_90_med_px < rin.esf_10_90_med_px - 0.15,
        "RL strictly narrows sigma=1.2 Gaussian step-edge ESF width");
    chk(max_halo_excess <= 2e-4f,
        "RL contrast-proportional clamp bounds EVERY pixel overshoot <= min(0.028, 0.14*loc_span)");
    chk(max_hue_err < 1e-5f, "RL preserves exact Oklab hue (max_hue_err < 1e-5 rad)");
}

/* ---- 10. P7 V4.1 Fix #6: 5x5 Vivid Iris/Neon Accent Chroma Retention + Moire Drop ---- */
static void test_p7_small_accent_chroma() {
    std::printf("\n=== [10] P7 V4.1 Fix #6: 5x5 Vivid Accent Retention (<3%% Loss) ===\n");
    const int W = 128, H = 128;
    const size_t n3 = static_cast<size_t>(W * H * 3);
    std::vector<float> img(n3, 0.25f), ref(n3, 0.25f); /* blurry neutral ref! */
    struct Dot { int cx, cy; float r, g, b; const char* name; };
    const Dot dots[3] = {
        {32, 32, 0.08f, 0.34f, 0.78f, "blue_iris"},
        {96, 32, 0.04f, 0.78f, 0.85f, "cyan_neon"},
        {64, 96, 0.76f, 0.10f, 0.14f, "crimson_maple"},
    };
    for (const auto& d : dots) {
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                const size_t i3 = static_cast<size_t>(((d.cy + dy) * W + (d.cx + dx)) * 3);
                img[i3] = d.r; img[i3+1] = d.g; img[i3+2] = d.b;
            }
    }
    DevBuf d_in, d_ref, d_out;
    chk(d_in.alloc(n3 * sizeof(float)) && d_ref.alloc(n3 * sizeof(float)) && d_out.alloc(n3 * sizeof(float)),
        "alloc accent bufs");
    cudaMemcpy(d_in.p, img.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ref.p, ref.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);

    FditOpticalV4Config cfg{};
    fdit_optical_v4_default_config(&cfg, FDIT_OPT_PRESET_V3_FAST);
    cfg.enable_rl = 0;
    cfg.enable_3dpop = 0;
    cfg.enable_bayer_noise = 0;
    cfg.highlight_shoulder_enable = 0;
    chk(fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, d_ref.f32(), W, H, d_out.f32(), W, H, &cfg, nullptr, 0, nullptr) == FDIT_OPT_OK,
        "optical_v4 accent chroma run ok");
    std::vector<float> out(n3);
    cudaMemcpy(out.data(), d_out.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);

    bool all_ok = true;
    for (const auto& d : dots) {
        const OkLab oki = lin_to_oklab(d.r, d.g, d.b);
        const float ci = std::hypot(oki.a, oki.b);
        const size_t i3 = static_cast<size_t>((d.cy * W + d.cx) * 3);
        const OkLab oko = lin_to_oklab(out[i3], out[i3+1], out[i3+2]);
        const float co = std::hypot(oko.a, oko.b);
        const float loss_pct = 100.0f * (ci - co) / std::max(ci, 1e-6f);
        std::printf("    5x5 %s: C %.4f -> %.4f (loss %.2f%%)\n", d.name, ci, co, loss_pct);
        if (loss_pct >= 3.0f) all_ok = false;
    }
    chk(all_ok, "all 5x5 vivid iris/neon/maple accents lose < 3% chroma");
}

/* ---- 11. P7 V4.1 Fix #5 & #7: Calibrated Shot Noise + Rubric Edge Cases ---- */
static void test_p7_noise_and_rubric() {
    std::printf("\n=== [11] P7 V4.1 Fix #5 (Bayer Noise) & Fix #7 (Rubric Safety + True Firefly) ===\n");
    const int W = 128, H = 128;
    const size_t n = static_cast<size_t>(W * H);
    const size_t n3 = n * 3u;
    /* Bright skin cheek L* ~= 0.80 -> Y ~= 0.51 */
    float cr, cg, cb;
    oklab_to_lin(0.80f, 0.032f, 0.031f, cr, cg, cb);
    std::vector<float> cheek(n3);
    for (size_t i = 0u; i < n3; i += 3u) { cheek[i] = cr; cheek[i+1] = cg; cheek[i+2] = cb; }
    DevBuf d_in, d_out;
    chk(d_in.alloc(n3 * sizeof(float)) && d_out.alloc(n3 * sizeof(float)), "alloc noise bufs");
    cudaMemcpy(d_in.p, cheek.data(), n3 * sizeof(float), cudaMemcpyHostToDevice);
    FditOpticalV4Config cfg{};
    fdit_optical_v4_default_config(&cfg, FDIT_OPT_PRESET_V3_FAST);
    cfg.enable_despike = 0; cfg.enable_wavelet_denoise = 0;
    cfg.enable_chroma_filter = 0; cfg.enable_rl = 0; cfg.enable_3dpop = 0; cfg.highlight_shoulder_enable = 0;
    cfg.noise_bokeh_mult = 1.0f; /* isolate focused bright cheek amplitude */
    chk(fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_out.f32(), W, H, &cfg, nullptr, 0, nullptr) == FDIT_OPT_OK,
        "bayer noise run ok");
    std::vector<float> nout(n3);
    cudaMemcpy(nout.data(), d_out.p, n3 * sizeof(float), cudaMemcpyDeviceToHost);
    FditOpticalRubric rn{};
    fdit_optical_rubric_eval_rgb_f32(nout.data(), W, H, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &rn);
    std::printf("    bright cheek Bayer noise: sigma_L*=%.5f ac1_h=%+.4f ac1_v=%+.4f\n",
                rn.flat_rms, rn.ac1_h, rn.ac1_v);
    chk(rn.flat_rms >= 0.0018 && rn.flat_rms <= 0.0042 &&
        std::fabs(rn.ac1_h) < 0.06 && std::fabs(rn.ac1_v) < 0.06,
        "bright cheek shot noise hits calibrated sigma_L* (~0.0029) & uncorrelated ac1 ~ 0");

    /* Rubric finiteness on all-0, all-1, and NaN/+Inf/-Inf inputs */
    std::vector<float> z0(n3, 0.0f), z1(n3, 1.0f), zn(n3, 0.5f);
    zn[0] = std::numeric_limits<float>::quiet_NaN();
    zn[15] = std::numeric_limits<float>::infinity();
    zn[30] = -std::numeric_limits<float>::infinity();
    FditOpticalRubric r0{}, r1{}, rx{};
    chk(fdit_optical_rubric_eval_rgb_f32(z0.data(), W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &r0) == FDIT_OPT_OK && rubric_all_finite(r0),
        "rubric finite on all-zero image");
    chk(fdit_optical_rubric_eval_rgb_f32(z1.data(), W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &r1) == FDIT_OPT_OK && rubric_all_finite(r1) && r1.clip_hi_frac == 1.0,
        "rubric finite on all-one image (clip_hi_frac == 1.0)");
    chk(fdit_optical_rubric_eval_rgb_f32(zn.data(), W, H, 0, nullptr, FDIT_SKIN_AUTO_WB, nullptr, 0, &rx) == FDIT_OPT_OK && rubric_all_finite(rx),
        "rubric finite on NaN/+-Inf-injected image");

    /* True isolated firefly count: 0 on vivid 8x8 maple leaf, exact 10 on 10 isolated emerald spikes! */
    std::vector<float> ff(n3, 0.30f);
    for (int y = 10; y < 18; ++y)
        for (int x = 10; x < 18; ++x) {
            const size_t i3 = static_cast<size_t>((y * W + x) * 3);
            ff[i3] = 0.05f; ff[i3+1] = 0.85f; ff[i3+2] = 0.12f; /* vivid 8x8 emerald leaf */
        }
    FditOpticalRubric r_leaf{};
    fdit_optical_rubric_eval_rgb_f32(ff.data(), W, H, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &r_leaf);
    for (int k = 0; k < 10; ++k) {
        const size_t i3 = static_cast<size_t>(((40 + k * 7) * W + (40 + k * 7)) * 3);
        ff[i3] = 0.10f; ff[i3+1] = 0.55f; ff[i3+2] = 0.25f; /* opposite-sign isolated emerald spike */
    }
    FditOpticalRubric r_ff{};
    fdit_optical_rubric_eval_rgb_f32(ff.data(), W, H, 0, nullptr, FDIT_SKIN_OFF, nullptr, 0, &r_ff);
    std::printf("    rubric firefly_cnt: 8x8_leaf=%lld +10_spikes=%lld\n",
                static_cast<long long>(r_leaf.firefly_cnt), static_cast<long long>(r_ff.firefly_cnt));
    chk(r_leaf.firefly_cnt == 0 && r_ff.firefly_cnt == 10,
        "rubric firefly_cnt: 0 FP on vivid 8x8 emerald leaf, exact 10 on isolated spikes");
}

/* ---- 11b. V4.2 3D-Pop Presets, 0-ULP V4.1 Neutrality, Full-Res FP64 Parity & Guards ---- */
static void host_blur_2d_exact(const std::vector<double>& src, std::vector<double>& dst, int W, int H, double sigma) {
    const int rad = std::max(1, static_cast<int>(std::ceil(4.0 * sigma)));
    std::vector<double> k(static_cast<size_t>(rad + 1));
    double sum = 1.0; k[0] = 1.0;
    for (int i = 1; i <= rad; ++i) {
        k[static_cast<size_t>(i)] = std::exp(-0.5 * static_cast<double>(i * i) / (sigma * sigma));
        sum += 2.0 * k[static_cast<size_t>(i)];
    }
    for (double& v : k) v /= sum;
    std::vector<double> tmp(src.size());
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            double a = k[0] * src[static_cast<size_t>(y * W + x)];
            for (int i = 1; i <= rad; ++i) {
                a += k[static_cast<size_t>(i)] * (
                    src[static_cast<size_t>(y * W + std::max(x - i, 0))] +
                    src[static_cast<size_t>(y * W + std::min(x + i, W - 1))]);
            }
            tmp[static_cast<size_t>(y * W + x)] = a;
        }
    }
    dst.resize(src.size());
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            double a = k[0] * tmp[static_cast<size_t>(y * W + x)];
            for (int i = 1; i <= rad; ++i) {
                a += k[static_cast<size_t>(i)] * (
                    tmp[static_cast<size_t>(std::max(y - i, 0) * W + x)] +
                    tmp[static_cast<size_t>(std::min(y + i, H - 1) * W + x)]);
            }
            dst[static_cast<size_t>(y * W + x)] = a;
        }
    }
}

static void host_v42_ref_fp64(
    const std::vector<float>& lin_in, std::vector<float>& lin_out,
    int W, int H, double k_b3, double k_b4, double toe_s, double halo_cap,
    const std::vector<double>* skin_w, double skin_mult)
{
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
    std::vector<double> L(n), a(n), b(n);
    for (size_t i = 0; i < n; ++i) {
        const double r = std::min(std::max(static_cast<double>(lin_in[i*3+0]), 0.0), 1.0);
        const double g = std::min(std::max(static_cast<double>(lin_in[i*3+1]), 0.0), 1.0);
        const double bl = std::min(std::max(static_cast<double>(lin_in[i*3+2]), 0.0), 1.0);
        const double lc = std::cbrt(std::max(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * bl, 0.0));
        const double mc = std::cbrt(std::max(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * bl, 0.0));
        const double sc = std::cbrt(std::max(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * bl, 0.0));
        L[i] = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
        a[i] = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
        b[i] = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
    }
    auto sstep = [](double lo, double hi, double x) {
        const double t = std::min(std::max((x - lo) / std::max(hi - lo, 1e-12), 0.0), 1.0);
        return t * t * (3.0 - 2.0 * t);
    };
    std::vector<double> g1, hf(n), hf_env, Ls, gxx(n, 0.0), gyy(n, 0.0), gxy(n, 0.0), Jxx, Jyy, Jxy, g2, g4, g8;
    host_blur_2d_exact(L, g1, W, H, 1.0);
    for (size_t i = 0; i < n; ++i) hf[i] = std::fabs(L[i] - g1[i]);
    host_blur_2d_exact(hf, hf_env, W, H, 7.0);
    host_blur_2d_exact(L, Ls, W, H, 0.9);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = static_cast<size_t>(y * W + x);
            const double gx = (x > 0 && x + 1 < W) ? 0.5 * (Ls[i + 1] - Ls[i - 1]) : 0.0;
            const double gy = (y > 0 && y + 1 < H) ? 0.5 * (Ls[i + W] - Ls[i - W]) : 0.0;
            gxx[i] = gx * gx; gyy[i] = gy * gy; gxy[i] = gx * gy;
        }
    }
    host_blur_2d_exact(gxx, Jxx, W, H, 2.5);
    host_blur_2d_exact(gyy, Jyy, W, H, 2.5);
    host_blur_2d_exact(gxy, Jxy, W, H, 2.5);
    host_blur_2d_exact(L, g2, W, H, 2.0);
    host_blur_2d_exact(L, g4, W, H, 4.0);
    host_blur_2d_exact(L, g8, W, H, 8.0);

    lin_out.resize(n * 3u);
    auto ok2lin_raw = [](double Lv, double av, double bv, double& rr, double& gg, double& bb) {
        const double l_ = Lv + 0.3963377774 * av + 0.2158037573 * bv;
        const double m_ = Lv - 0.1055613458 * av - 0.0638541728 * bv;
        const double s_ = Lv - 0.0894841775 * av - 1.2914855480 * bv;
        const double l = l_*l_*l_, m = m_*m_*m_, s = s_*s_*s_;
        rr =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
        gg = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
        bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    };
    for (size_t i = 0; i < n; ++i) {
        const double mf = sstep(0.0028, 0.0095, hf_env[i]);
        const double tr = Jxx[i] + Jyy[i];
        const double df = Jxx[i] - Jyy[i];
        const double disc = std::sqrt(std::max(df * df + 4.0 * Jxy[i] * Jxy[i], 0.0));
        const double lam2 = std::max(0.5 * (tr - disc), 0.0);
        const double E = std::sqrt(std::max(tr, 0.0));
        const double coh = disc / (tr + 1e-8);
        const double m_e = sstep(0.0035, 0.015, E);
        const double m_tc = std::max(coh, sstep(0.0018, 0.007, std::sqrt(lam2)));
        const double m_st = m_e * (0.35 + 0.65 * m_tc);
        const double m_ah = 1.0 - 0.68 * sstep(0.065, 0.155, E);
        const double ws = skin_w ? (*skin_w)[i] : 0.0;
        const double gs = 1.0 - (1.0 - skin_mult) * ws;
        const double mt = sstep(0.03, 0.14, L[i]) * (1.0 - sstep(0.84, 0.95, L[i]));
        const double gate = mf * m_st * m_ah * gs * mt;
        const double raw_dl = gate * (k_b3 * (g2[i] - g4[i]) + k_b4 * (g4[i] - g8[i]));
        const double dl = halo_cap * std::tanh(raw_dl / std::max(halo_cap, 1e-5));
        const double L1 = std::min(std::max(L[i] + dl, 0.0), 1.0);
        const double L2 = std::min(std::max(L1 - toe_s * L1 * std::pow(1.0 - L1, 2.4), 0.0), 1.0);
        const double cr = (L[i] > 1e-4) ? std::min(std::max(L2 / std::max(L[i], 1e-4), 0.92), 1.04) : 1.0;
        double rr, gg, bb;
        const double a1 = a[i] * cr, b1 = b[i] * cr;
        ok2lin_raw(L2, a1, b1, rr, gg, bb);
        if (rr < 0.0 || gg < 0.0 || bb < 0.0 || rr > 1.0 || gg > 1.0 || bb > 1.0) {
            double lo = 0.0, hi = 1.0;
            for (int bi = 0; bi < 12; ++bi) {
                const double mid = 0.5 * (lo + hi);
                double rm, gm, bm;
                ok2lin_raw(L2, a1 * mid, b1 * mid, rm, gm, bm);
                if (rm >= 0.0 && gm >= 0.0 && bm >= 0.0 && rm <= 1.0 && gm <= 1.0 && bm <= 1.0) lo = mid;
                else hi = mid;
            }
            ok2lin_raw(L2, a1 * lo, b1 * lo, rr, gg, bb);
        }
        lin_out[i*3+0] = static_cast<float>(std::min(std::max(rr, 0.0), 1.0));
        lin_out[i*3+1] = static_cast<float>(std::min(std::max(gg, 0.0), 1.0));
        lin_out[i*3+2] = static_cast<float>(std::min(std::max(bb, 0.0), 1.0));
    }
}

static void test_v42_3dpop() {
    std::printf("\n=== [11b] V4.2 3D-Pop Presets, 0-ULP V4.1 Bypass & Full-Res FP64 Parity ===\n");
    FditOpticalV4Config c_bal{}, c_lei{}, c_leg{};
    fdit_optical_v4_default_config(&c_bal, FDIT_OPT_PRESET_V42_BALANCED);
    fdit_optical_v4_default_config(&c_lei, FDIT_OPT_PRESET_V42_LEICA_POP);
    fdit_optical_v4_default_config(&c_leg, FDIT_OPT_PRESET_V41_LEGACY);
    chk(c_bal.enable_3dpop == 1 && c_bal.pop_strength == 1.0f &&
        std::fabs(c_bal.pop_k_b3 - 0.2866f) < 1e-6f && std::fabs(c_bal.pop_k_b4 - 0.0681f) < 1e-6f &&
        std::fabs(c_bal.pop_toe_s - 0.0781f) < 1e-6f && std::fabs(c_bal.pop_halo_cap - 0.040f) < 1e-6f &&
        std::fabs(c_bal.pop_skin_mult - 0.25f) < 1e-6f,
        "V4.2-balanced baked as default (k3=0.2866, k4=0.0681, toe=0.0781, cap=0.040, skin=0.25)");
    chk(c_lei.enable_3dpop == 1 && c_lei.pop_strength == 1.0f &&
        std::fabs(c_lei.pop_k_b3 - 0.4719f) < 1e-6f && std::fabs(c_lei.pop_k_b4 - 0.1239f) < 1e-6f &&
        std::fabs(c_lei.pop_toe_s - 0.0891f) < 1e-6f && std::fabs(c_lei.pop_halo_cap - 0.048f) < 1e-6f,
        "V4.2-leica-pop preset matches calibrated gains (k3=0.4719, k4=0.1239, toe=0.0891, cap=0.048)");
    chk(c_leg.enable_3dpop == 0 && c_leg.pop_strength == 0.0f,
        "V41_LEGACY preset disables 3D-Pop cleanly");

    /* Rich synthetic scene: left half = smooth bokeh gradient, right half = multi-scale 3D texture + vivid stripe */
    const int W = 160, H = 128;
    const size_t n = static_cast<size_t>(W * H), n3 = n * 3u;
    std::vector<float> scene(n3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = static_cast<size_t>(y * W + x);
            double L = 0.25 + 0.50 * (static_cast<double>(y) / H);
            double av = 0.015, bv = 0.025;
            if (x >= W / 2) {
                /* Multi-band coherent folds (period ~12px, ~24px) + crisp fine edge (period ~3px) */
                L += 0.075 * std::sin(2.0 * 3.14159265 * x / 12.0 + 0.3 * std::sin(y / 14.0))
                   + 0.045 * std::cos(2.0 * 3.14159265 * (x + y) / 24.0)
                   + 0.022 * std::sin(2.0 * 3.14159265 * x / 3.0);
                if (y >= 40 && y < 70 && x >= 110 && x < 140) { av = 0.14; bv = 0.09; }
            }
            L = std::min(std::max(L, 0.05), 0.92);
            float rr, gg, bb;
            oklab_to_lin(static_cast<float>(L), static_cast<float>(av), static_cast<float>(bv), rr, gg, bb);
            scene[i*3+0] = rr; scene[i*3+1] = gg; scene[i*3+2] = bb;
        }
    }
    DevBuf d_in, d_o1, d_o2, d_o3;
    chk(d_in.alloc(n3 * 4u) && d_o1.alloc(n3 * 4u) && d_o2.alloc(n3 * 4u) && d_o3.alloc(n3 * 4u),
        "alloc V4.2 test bufs");
    cudaMemcpy(d_in.p, scene.data(), n3 * 4u, cudaMemcpyHostToDevice);

    /* Guard rejection: NaN / negative / out-of-range V4.2 config fields */
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    int bad_rej = 0;
    {
        FditOpticalV4Config t = c_bal; t.pop_strength = qnan;
        if (fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &t, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG) ++bad_rej;
        t = c_bal; t.pop_strength = -0.1f;
        if (fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &t, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG) ++bad_rej;
        t = c_bal; t.pop_strength = 2.5f;
        if (fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &t, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG) ++bad_rej;
        t = c_bal; t.pop_k_b3 = pinf;
        if (fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &t, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG) ++bad_rej;
        t = c_bal; t.pop_toe_s = 0.8f;
        if (fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &t, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG) ++bad_rej;
        t = c_bal; t.pop_skin_mult = 1.2f;
        if (fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &t, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG) ++bad_rej;
        t = c_bal; t.pop_halo_cap = -0.01f;
        if (fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &t, nullptr, 0, nullptr) == FDIT_OPT_ERR_ARG) ++bad_rej;
    }
    chk(bad_rej == 7, "V4.2 config rejects NaN/Inf/negative/out-of-range pop_* fields (7/7)");

    /* 0-ULP bit-exact V4.1 neutrality: V41_LEGACY == enable_3dpop=0 == pop_strength=0.0f
     * (use FDIT_SKIN_OFF to avoid non-associative parallel FP32 atomicAdd rounding in AUTO_WB grey-world). */
    FditOpticalV4Config c_leg_d = c_leg; c_leg_d.skin_mode = FDIT_SKIN_OFF;
    FditOpticalV4Config c_s0 = c_bal; c_s0.pop_strength = 0.0f; c_s0.skin_mode = FDIT_SKIN_OFF;
    FditOpticalV4Config c_e0 = c_lei; c_e0.enable_3dpop = 0;    c_e0.skin_mode = FDIT_SKIN_OFF;
    chk(fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &c_leg_d, nullptr, 0, nullptr) == FDIT_OPT_OK &&
        fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o2.f32(), W, H, &c_s0, nullptr, 0, nullptr) == FDIT_OPT_OK &&
        fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o3.f32(), W, H, &c_e0, nullptr, 0, nullptr) == FDIT_OPT_OK,
        "V4.1 legacy / pop_strength=0 / enable_3dpop=0 runs ok");
    std::vector<float> h1(n3), h2(n3), h3(n3);
    cudaMemcpy(h1.data(), d_o1.p, n3 * 4u, cudaMemcpyDeviceToHost);
    cudaMemcpy(h2.data(), d_o2.p, n3 * 4u, cudaMemcpyDeviceToHost);
    cudaMemcpy(h3.data(), d_o3.p, n3 * 4u, cudaMemcpyDeviceToHost);
    chk(std::memcmp(h1.data(), h2.data(), n3 * 4u) == 0 && std::memcmp(h1.data(), h3.data(), n3 * 4u) == 0,
        "V4.2 pop_strength=0.0f & enable_3dpop=0 are 0-ULP bit-exact with V41_LEGACY (memcmp==0)");

    /* Isolated Stage 8b parity vs exact full-res FP64 reference (V4.2-balanced & V4.2-leica-pop) */
    for (int pi = 0; pi < 2; ++pi) {
        const char* pname = (pi == 0) ? "V4.2-balanced" : "V4.2-leica-pop";
        FditOpticalV4Config cp{};
        fdit_optical_v4_default_config(&cp, pi == 0 ? FDIT_OPT_PRESET_V42_BALANCED : FDIT_OPT_PRESET_V42_LEICA_POP);
        cp.enable_despike = 0; cp.enable_wavelet_denoise = 0; cp.enable_chroma_filter = 0;
        cp.enable_rl = 0; cp.enable_bayer_noise = 0; cp.highlight_shoulder_enable = 0;
        cp.skin_mode = FDIT_SKIN_OFF;
        chk(fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &cp, nullptr, 0, nullptr) == FDIT_OPT_OK,
            pi == 0 ? "isolated V4.2-balanced ok" : "isolated V4.2-leica-pop ok");
        cudaMemcpy(h1.data(), d_o1.p, n3 * 4u, cudaMemcpyDeviceToHost);
        std::vector<float> href;
        host_v42_ref_fp64(scene, href, W, H, cp.pop_k_b3, cp.pop_k_b4, cp.pop_toe_s, cp.pop_halo_cap, nullptr, cp.pop_skin_mult);
        double dot = 0.0, ng = 0.0, nr = 0.0, sum_abs = 0.0, max_abs = 0.0, d_dot = 0.0, d_ng = 0.0, d_nr = 0.0;
        int bad_oob = 0;
        for (size_t i = 0; i < n3; ++i) {
            const double gv = h1[i], rv = href[i], iv = scene[i];
            if (!std::isfinite(gv) || gv < 0.0 || gv > 1.0) ++bad_oob;
            dot += gv * rv; ng += gv * gv; nr += rv * rv;
            const double dg = gv - iv, dr = rv - iv;
            d_dot += dg * dr; d_ng += dg * dg; d_nr += dr * dr;
            const double ae = std::fabs(gv - rv);
            sum_abs += ae; max_abs = std::max(max_abs, ae);
        }
        const double cos_rgb = dot / std::sqrt(std::max(ng * nr, 1e-30));
        const double cos_delta = d_dot / std::sqrt(std::max(d_ng * d_nr, 1e-30));
        std::printf("    %s vs exact FP64 full-res: cos=%.7f delta_cos=%.5f mean_abs=%.5f max_abs=%.5f oob=%d\n",
                    pname, cos_rgb, cos_delta, sum_abs / n3, max_abs, bad_oob);
        chk(bad_oob == 0 && cos_rgb >= 0.9999 && cos_delta >= 0.985 && (sum_abs / n3) < 0.0015,
            pi == 0 ? "V4.2-balanced matches exact FP64 ref (cos>=0.9999, delta_cos>=0.985)"
                    : "V4.2-leica-pop matches exact FP64 ref (cos>=0.9999, delta_cos>=0.985)");
    }

    /* Bokeh 0% relief & skin <= 0.25x relief check (toe_s = 0 to isolate pure mid-band dL) */
    {
        FditOpticalV4Config cb = c_lei;
        cb.enable_despike = 0; cb.enable_wavelet_denoise = 0; cb.enable_chroma_filter = 0;
        cb.enable_rl = 0; cb.enable_bayer_noise = 0; cb.highlight_shoulder_enable = 0;
        cb.pop_toe_s = 0.0f; cb.skin_mode = FDIT_SKIN_OFF;
        fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o1.f32(), W, H, &cb, nullptr, 0, nullptr);
        cudaMemcpy(h1.data(), d_o1.p, n3 * 4u, cudaMemcpyDeviceToHost);
        double max_bk_dl = 0.0, sum_tex_off = 0.0;
        for (int y = 20; y < H - 20; ++y) {
            for (int x = 10; x < 50; ++x) {
                const size_t i3 = static_cast<size_t>((y * W + x) * 3);
                max_bk_dl = std::max(max_bk_dl, static_cast<double>(std::fabs(
                    lin_to_oklab(h1[i3], h1[i3+1], h1[i3+2]).L -
                    lin_to_oklab(scene[i3], scene[i3+1], scene[i3+2]).L)));
            }
            for (int x = 100; x < 140; ++x) {
                const size_t i3 = static_cast<size_t>((y * W + x) * 3);
                sum_tex_off += std::fabs(lin_to_oklab(h1[i3], h1[i3+1], h1[i3+2]).L -
                                         lin_to_oklab(scene[i3], scene[i3+1], scene[i3+2]).L);
            }
        }
        /* Apply FACE_ROI over textured box [90..150] x [10..118] -> relief must drop to <= 0.26x! */
        FditFaceRoi roi{90.0f, 10.0f, 150.0f, 118.0f, 1.0f, /*is_box=*/1};
        cb.skin_mode = FDIT_SKIN_FACE_ROI; cb.face_rois = &roi; cb.num_face_rois = 1;
        fdit_darkroom_optical_v4_f32(d_in.f32(), W, H, nullptr, 0, 0, d_o2.f32(), W, H, &cb, nullptr, 0, nullptr);
        cudaMemcpy(h2.data(), d_o2.p, n3 * 4u, cudaMemcpyDeviceToHost);
        double sum_tex_skin = 0.0;
        for (int y = 20; y < H - 20; ++y) {
            for (int x = 100; x < 140; ++x) {
                const size_t i3 = static_cast<size_t>((y * W + x) * 3);
                sum_tex_skin += std::fabs(lin_to_oklab(h2[i3], h2[i3+1], h2[i3+2]).L -
                                          lin_to_oklab(scene[i3], scene[i3+1], scene[i3+2]).L);
            }
        }
        const double skin_ratio = sum_tex_skin / std::max(sum_tex_off, 1e-12);
        std::printf("    bokeh max|dL|=%.2e | texture skin/off ratio=%.4f (target <= 0.26)\n", max_bk_dl, skin_ratio);
        chk(max_bk_dl < 1e-6 && sum_tex_off > 1.0 && skin_ratio <= 0.26,
            "V4.2 delivers exact 0% bokeh relief & <=0.25x skin relief with strong textured pop");
    }

    /* Odd-size + NaN/Inf pixel safety (37 x 29) */
    {
        const int ow = 37, oh = 29;
        std::vector<float> odd(static_cast<size_t>(ow * oh * 3), 0.35f);
        odd[0] = qnan; odd[3] = pinf; odd[6] = -pinf;
        DevBuf di, do_;
        di.alloc(odd.size() * 4u); do_.alloc(odd.size() * 4u);
        cudaMemcpy(di.p, odd.data(), odd.size() * 4u, cudaMemcpyHostToDevice);
        const int32_t rc = fdit_darkroom_optical_v4_f32(di.f32(), ow, oh, nullptr, 0, 0, do_.f32(), ow, oh, &c_lei, nullptr, 0, nullptr);
        cudaMemcpy(odd.data(), do_.p, odd.size() * 4u, cudaMemcpyDeviceToHost);
        bool all_ok = (rc == FDIT_OPT_OK);
        for (float v : odd) if (!std::isfinite(v) || v < 0.0f || v > 1.0f) all_ok = false;
        chk(all_ok, "V4.2 odd-size 37x29 + NaN/+-Inf pixel input -> 100% finite in [0,1]");
    }
}

/* ---- 12. CUDA-Graph Capture + [0,0,0] B VRAM Leak + Real 6 MP Perf Benchmark ---- */
static void test_graph_leak_and_bench() {
    std::printf("\n=== [12] CUDA-Graph Capture, [0,0,0] B VRAM Leak & 6 MP Perf Bench ===\n");
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    /* CUDA-Graph capture safety check with pre-allocated workspace! */
    {
        const int iw = 192, ih = 192, ow = 128, oh = 128;
        const size_t wsb = fdit_darkroom_optical_v4_ws_bytes(iw, ih, ow, oh);
        DevBuf d_in, d_out, d_u8, d_ws;
        chk(d_in.alloc(iw * ih * 3u * sizeof(float)) &&
            d_out.alloc(ow * oh * 3u * sizeof(float)) &&
            d_u8.alloc(ow * oh * 3u) &&
            d_ws.alloc(wsb), "alloc graph test bufs");
        cudaMemsetAsync(d_in.p, 0, d_in.sz, stream);
        cudaStreamSynchronize(stream);

        FditVaeDespikeConfig dc_ok{};
        fdit_vae_despike_default_config(&dc_ok);
        dc_ok.enable_oklab_impulse = 1;
        FditOpticalV4Config vc{};
        fdit_optical_v4_default_config(&vc, FDIT_OPT_PRESET_V41_SUPERSAMPLE);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        int32_t rc1 = fdit_vae_despike_rgb_f32(d_in.f32(), d_in.f32(), iw, ih, &dc_ok, d_ws.p, wsb, nullptr, stream);
        int32_t rc2 = fdit_darkroom_optical_v4_f32(d_in.f32(), iw, ih, nullptr, 0, 0, d_out.f32(), ow, oh, &vc, d_ws.p, wsb, stream);
        int32_t rc3 = fdit_quantize_rgb_f32_to_u8_tpdf(d_out.f32(), d_u8.u8(), ow, oh, 1, 0, 0, 1u, FDIT_DITHER_TPDF_PHILOX, stream);
        cudaError_t ce2 = cudaStreamEndCapture(stream, &graph);
        cudaError_t ce3 = (ce2 == cudaSuccess && graph) ? cudaGraphInstantiate(&exec, graph, 0) : cudaErrorUnknown;
        cudaError_t ce4 = (ce3 == cudaSuccess) ? cudaGraphLaunch(exec, stream) : cudaErrorUnknown;
        cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        chk(ce == cudaSuccess && ce2 == cudaSuccess && ce3 == cudaSuccess && ce4 == cudaSuccess &&
            rc1 == FDIT_OPT_OK && rc2 == FDIT_OPT_OK && rc3 == FDIT_OPT_OK,
            "CUDA-Graph capture & replay of in-place despike (oklab_impulse=1, d_ws) + V4.1 optical + TPDF succeeds");
    }

    /* 3-cycle [0, 0, 0] B VRAM leak check (transient auto-ws path!) */
    const size_t base_vram = used_vram_bytes();
    long long deltas[3] = {};
    for (int cy = 0; cy < 3; ++cy) {
        DevBuf d_in, d_out;
        d_in.alloc(256u * 256u * 3u * sizeof(float));
        d_out.alloc(192u * 192u * 3u * sizeof(float));
        cudaMemset(d_in.p, 0, d_in.sz);
        FditOpticalV4Config vc{};
        fdit_optical_v4_default_config(&vc, FDIT_OPT_PRESET_V41_SUPERSAMPLE);
        fdit_darkroom_optical_v4_f32(d_in.f32(), 256, 256, nullptr, 0, 0, d_out.f32(), 192, 192, &vc, nullptr, 0, stream);
        d_in.free(); d_out.free();
        deltas[cy] = static_cast<long long>(used_vram_bytes()) - static_cast<long long>(base_vram);
    }
    std::printf("    3-cycle VRAM deltas: [%lld, %lld, %lld] B\n", deltas[0], deltas[1], deltas[2]);
    chk(deltas[0] == 0 && deltas[1] == 0 && deltas[2] == 0, "VRAM leak test == [0, 0, 0] B");

    /* Real 6 MP (2048x2944) & 1.4x (2880x4144 -> 2048x2944) GPU Event Benchmarks */
    auto bench = [&](const char* label, int iters, auto&& fn) {
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        fn(); fn(); cudaStreamSynchronize(stream);
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        std::printf("    [BENCH] %-42s : %.3f ms/frame\n", label, ms / static_cast<float>(iters));
        return ms / static_cast<float>(iters);
    };

    const int W6 = 2048, H6 = 2944;
    const int WS = 2880, HS = 4144;
    const size_t ws_v4 = fdit_darkroom_optical_v4_ws_bytes(WS, HS, W6, H6);
    DevBuf d_s, d_6, d_u8, d_ws;
    if (d_s.alloc(static_cast<size_t>(WS) * HS * 3u * sizeof(float)) &&
        d_6.alloc(static_cast<size_t>(W6) * H6 * 3u * sizeof(float)) &&
        d_u8.alloc(static_cast<size_t>(W6) * H6 * 3u) &&
        d_ws.alloc(ws_v4))
    {
        cudaMemsetAsync(d_s.p, 0, d_s.sz, stream);
        cudaMemsetAsync(d_6.p, 0, d_6.sz, stream);
        cudaStreamSynchronize(stream);

        FditVaeDespikeConfig dc{}; fdit_vae_despike_default_config(&dc);
        bench("P5 despike 8N in-place w/ d_ws (1MP)", 20, [&]() {
            fdit_vae_despike_rgb_f32(d_6.f32(), d_6.f32(), 832, 1216, &dc, d_ws.p, ws_v4, nullptr, stream);
        });
        bench("P5 despike 8N in-place w/ d_ws (6MP)", 10, [&]() {
            fdit_vae_despike_rgb_f32(d_6.f32(), d_6.f32(), W6, H6, &dc, d_ws.p, ws_v4, nullptr, stream);
        });
        bench("P5 despike 8N out-of-place (6MP)", 10, [&]() {
            fdit_vae_despike_rgb_f32(d_6.f32(), d_s.f32(), W6, H6, &dc, nullptr, 0, nullptr, stream);
        });
        bench("P5 TPDF Philox quant (2048x2944 6MP)", 10, [&]() {
            fdit_quantize_rgb_f32_to_u8_tpdf(d_6.f32(), d_u8.u8(), W6, H6, 1, 0, 0, 101u, FDIT_DITHER_TPDF_PHILOX, stream);
        });
        bench("P7 MKS2021 (2880x4144 -> 2048x2944)", 10, [&]() {
            fdit_resize_mks2021_linear_f32(d_s.f32(), WS, HS, d_6.f32(), W6, H6, 1.0f, 0.014f, d_ws.p, ws_v4, stream);
        });
        FditOpticalV4Config cv3{}, cv4{}, cv4_leg{};
        fdit_optical_v4_default_config(&cv3, FDIT_OPT_PRESET_V3_FAST);
        fdit_optical_v4_default_config(&cv4, FDIT_OPT_PRESET_V42_BALANCED);
        fdit_optical_v4_default_config(&cv4_leg, FDIT_OPT_PRESET_V41_LEGACY);
        bench("P7 V3+V4.2 1x chain (2048x2944 6MP)", 5, [&]() {
            fdit_darkroom_optical_v4_f32(d_6.f32(), W6, H6, nullptr, 0, 0, d_6.f32(), W6, H6, &cv3, d_ws.p, ws_v4, stream);
        });
        auto bench_ret = [&](const char* label, int iters, auto fn) -> float {
            fn(); cudaStreamSynchronize(stream);
            cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            const float avg = ms / static_cast<float>(iters);
            std::printf("    %-42s : %.3f ms\n", label, avg);
            return avg;
        };
        const float ms_v41 = bench_ret("P7 V4.1 legacy 1.4x (2880x4144->6MP)", 8, [&]() {
            fdit_darkroom_optical_v4_f32(d_s.f32(), WS, HS, nullptr, 0, 0, d_6.f32(), W6, H6, &cv4_leg, d_ws.p, ws_v4, stream);
        });
        const float ms_v42 = bench_ret("P7 V4.2-balanced 1.4x (2880x4144->6MP)", 8, [&]() {
            fdit_darkroom_optical_v4_f32(d_s.f32(), WS, HS, nullptr, 0, 0, d_6.f32(), W6, H6, &cv4, d_ws.p, ws_v4, stream);
        });
        const float v42_delta = ms_v42 - ms_v41;
        std::printf("    %-42s : %+.3f ms (target <= 0.800 ms)\n", "V4.2 3D-Pop incremental overhead @ 6MP", v42_delta);
        chk(v42_delta <= 0.80f, "V4.2 3D-Pop incremental overhead @ 6MP <= 0.80 ms");
    } else {
        std::printf("    [SKIP] insufficient VRAM for 12MP->6MP bench\n");
    }

    cudaStreamDestroy(stream);
}

} /* namespace */

int main() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::fprintf(stderr, "No CUDA device available!\n");
        return 2;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("Ferrite-DiT Wave 1 Lane A (P5+P6+P7 V4.1) Test Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_api_guards();
    test_p5_despiker();
    test_p5_tpdf();
    test_p6_seedvr2();
    test_p7_weave_vs_bokeh();
    test_p7_gamut_safe_and_shoulder();
    test_p7_skin_modes();
    test_p7_mks2021();
    test_p7_rl_deconv();
    test_p7_small_accent_chroma();
    test_p7_noise_and_rubric();
    test_v42_3dpop();
    test_graph_leak_and_bench();

    std::printf("\n========================================\n");
    std::printf("SUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
    std::printf("========================================\n");
    return (g_fail == 0) ? 0 : 1;
}
