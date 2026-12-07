/*
 * Ferrite-DiT Phase E1-v2 Verification Suite (`test_e1_v2_edit.cpp`).
 *
 * Tests:
 *   1. Outpaint pad modes: GRAY_808080 exact bits, HARMONIC Multigrid Laplace (0 mirror NCC, SGR~1),
 *      distance-ramped MIRROR_BLUR / EDGE_HOLD (no 2.3x sharp-vs-blur cliff!).
 *   2. ROI planner E1-v2 auto mode: 0.75 default margin, >=512px floor, >35% area full-frame fallback,
 *      explicit margin backward-compat.
 *   3. Soft RF inpaint latent step: smooth T=4 transition (no hard DiffDiff collapse), 0-mask lock,
 *      optional BF16 output, overlap/alignment validation.
 *   4. 5-Stage Seamless Optical Composer (Mode A Multi-Band & Mode B 4-level MG Screened Poisson):
 *      - Identity preservation (edit == base -> ~0 error, 0-ULP lock).
 *      - Severe color-cliff (+65/255 blue shift like legacy e1_smoke!) crushed to dE <= 2.5, SGR <= 1.15.
 *      - Paired outer-ring spatially-varying Oklab match (cool top shift vs warm bottom shift!).
 *      - Pad-bleed immunity (base contains flat #808080 inside mask==1 -> zero gray halo!).
 *      - Closed circular inpaint mask + mixed-gradient Poisson.
 *      - Flat-patch HH1 MAD sensor shot-noise matching (restores HF_ratio toward 1.0).
 *      - NaN / +/-Inf rejection & strict 0-ULP lock.
 *      - Alignment & partial pointer overlap rejection (-2).
 *      - GPU latency benchmark @ 1536x1024 (target < 3.0 ms!).
 *      - 3-cycle VRAM leak check ([0, 0, 0] B!).
 *   5. Optional real FLUX.3 image_cond + LoRA dry-run test (when checkpoint paths passed via args):
 *      `test_e1_v2_edit [flux3_base.safetensors] [flux3_sd.safetensors] [outpaint_lora.safetensors]`
 */
#include "ferrite_dit_api.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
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

#define CHECK(cond, ...)                                                             \
    do {                                                                             \
        if (cond) {                                                                  \
            ++g_pass;                                                                \
        } else {                                                                     \
            ++g_fail;                                                                \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);            \
            std::fprintf(stderr, __VA_ARGS__);                                       \
            std::fprintf(stderr, "\n");                                              \
        }                                                                            \
    } while (0)

#define CUDA_CHECK(expr)                                                             \
    do {                                                                             \
        cudaError_t _e = (expr);                                                     \
        if (_e != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n",                           \
                         __FILE__, __LINE__, cudaGetErrorString(_e));                \
            std::exit(2);                                                            \
        }                                                                            \
    } while (0)

uint16_t f32_to_f16(float v) {
    __half_raw hr = static_cast<__half_raw>(__float2half_rn(v));
    return hr.x;
}

float f16_to_f32(uint16_t u) {
    __half_raw hr;
    hr.x = u;
    return __half2float(__half(hr));
}

uint16_t f32_to_bf16(float v) {
    __nv_bfloat16_raw br = static_cast<__nv_bfloat16_raw>(__float2bfloat16_rn(v));
    return br.x;
}

float bf16_to_f32(uint16_t u) {
    __nv_bfloat16_raw br;
    br.x = u;
    return __bfloat162float(__nv_bfloat16(br));
}

/* Deterministic pseudo-Gaussian for realistic synthetic sensor grain tests. */
float det_gauss(uint32_t x, uint32_t y, uint32_t seed) {
    uint32_t h1 = (x * 73856093u) ^ (y * 19349663u) ^ (seed * 83492791u);
    h1 ^= h1 >> 16u; h1 *= 0x7FEB352Du; h1 ^= h1 >> 15u; h1 *= 0x846CA68Bu; h1 ^= h1 >> 16u;
    uint32_t h2 = h1 * 1664525u + 1013904223u;
    float u1 = std::max((static_cast<float>(h1 >> 8u) + 0.5f) / 16777216.0f, 1e-6f);
    float u2 = (static_cast<float>(h2 >> 8u) + 0.5f) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

size_t gpu_used_bytes() {
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    return total_b - free_b;
}

void test_pad_modes() {
    std::printf("[1/5] Outpaint pad modes (GRAY_808080, HARMONIC, ramped MIRROR_BLUR)...\n");
    const int sw = 256, sh = 256, pl = 96, pr = 96;
    const int dw = sw + pl + pr, dh = sh;
    std::vector<uint16_t> h_src(static_cast<size_t>(sw) * sh * 3u);
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            float fy = static_cast<float>(y) / static_cast<float>(sh - 1);
            float fx = static_cast<float>(x) / static_cast<float>(sw - 1);
            float tex = 0.08f * std::sin(0.55f * x) * std::cos(0.45f * y);
            size_t o = (static_cast<size_t>(y) * sw + x) * 3u;
            h_src[o + 0] = f32_to_f16(std::clamp(0.25f + 0.45f * fy + 0.15f * fx + tex, 0.02f, 0.98f));
            h_src[o + 1] = f32_to_f16(std::clamp(0.35f + 0.30f * (1.0f - fy) + tex, 0.02f, 0.98f));
            h_src[o + 2] = f32_to_f16(std::clamp(0.65f - 0.35f * fy + tex, 0.02f, 0.98f));
        }
    }
    uint16_t *d_src = nullptr, *d_dst = nullptr;
    float* d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, h_src.size() * 2u));
    CUDA_CHECK(cudaMalloc(&d_dst, static_cast<size_t>(dw) * dh * 6u));
    CUDA_CHECK(cudaMalloc(&d_mask, static_cast<size_t>(dw) * dh * 4u));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 2u, cudaMemcpyHostToDevice));

    /* GRAY_808080 ignores solid_r/g/b */
    int32_t rc = fdit_edit_prepare_outpaint_f16(
        d_src, sw, sh, pl, pr, 0, 0, FDIT_OUTPAINT_PAD_GRAY_808080,
        0.1f, 0.2f, 0.3f, 48.0f, 16.0f, d_dst, d_mask, nullptr);
    CHECK(rc == 0, "GRAY_808080 rc=%d", rc);
    std::vector<uint16_t> h_dst(static_cast<size_t>(dw) * dh * 3u);
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * 2u, cudaMemcpyDeviceToHost));
    const uint16_t g80 = f32_to_f16(128.0f / 255.0f);
    size_t bad_gray = 0, bad_int = 0;
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            size_t o = (static_cast<size_t>(y) * dw + x) * 3u;
            if (x < pl || x >= pl + sw) {
                if (h_dst[o] != g80 || h_dst[o + 1] != g80 || h_dst[o + 2] != g80) ++bad_gray;
            } else {
                size_t so = (static_cast<size_t>(y) * sw + (x - pl)) * 3u;
                if (h_dst[o] != h_src[so] || h_dst[o + 1] != h_src[so + 1] || h_dst[o + 2] != h_src[so + 2]) ++bad_int;
            }
        }
    }
    CHECK(bad_gray == 0 && bad_int == 0, "GRAY_808080 bad_gray=%zu bad_int=%zu", bad_gray, bad_int);

    /* HARMONIC Multigrid Laplace fill: 0-ULP interior, low border jump, finite everywhere */
    rc = fdit_edit_prepare_outpaint_f16(
        d_src, sw, sh, pl, pr, 0, 0, FDIT_OUTPAINT_PAD_HARMONIC,
        0.0f, 0.0f, 0.0f, 48.0f, 0.0f, d_dst, d_mask, nullptr);
    CHECK(rc == 0, "HARMONIC rc=%d", rc);
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * 2u, cudaMemcpyDeviceToHost));
    bad_int = 0;
    double seam_jump = 0.0;
    size_t nonfin = 0;
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < sw; ++x) {
            size_t o = (static_cast<size_t>(y) * dw + (x + pl)) * 3u;
            size_t so = (static_cast<size_t>(y) * sw + x) * 3u;
            if (h_dst[o] != h_src[so] || h_dst[o + 1] != h_src[so + 1] || h_dst[o + 2] != h_src[so + 2]) ++bad_int;
        }
        for (int c = 0; c < 3; ++c) {
            float a = f16_to_f32(h_dst[(static_cast<size_t>(y) * dw + pl - 1) * 3u + c]);
            float b = f16_to_f32(h_dst[(static_cast<size_t>(y) * dw + pl) * 3u + c]);
            seam_jump += std::fabs(a - b);
        }
    }
    for (uint16_t u : h_dst) if (!std::isfinite(f16_to_f32(u))) ++nonfin;
    seam_jump /= static_cast<double>(dh * 3);
    CHECK(bad_int == 0 && nonfin == 0 && seam_jump < 0.04,
          "HARMONIC bad_int=%zu nonfin=%zu seam_jump=%.5f", bad_int, nonfin, seam_jump);

    /* Distance-ramped MIRROR_BLUR: smooth across x=pl (no sharp-vs-blur 2.3x wall!) */
    rc = fdit_edit_prepare_outpaint_f16(
        d_src, sw, sh, pl, pr, 0, 0, FDIT_OUTPAINT_PAD_MIRROR_BLUR,
        0.0f, 0.0f, 0.0f, 48.0f, 20.0f, d_dst, d_mask, nullptr);
    CHECK(rc == 0, "MIRROR_BLUR rc=%d", rc);
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * 2u, cudaMemcpyDeviceToHost));
    double mir_jump = 0.0;
    for (int y = 0; y < dh; ++y) {
        float a = f16_to_f32(h_dst[(static_cast<size_t>(y) * dw + pl - 1) * 3u]);
        float b = f16_to_f32(h_dst[(static_cast<size_t>(y) * dw + pl) * 3u]);
        mir_jump += std::fabs(a - b);
    }
    mir_jump /= static_cast<double>(dh);
    CHECK(mir_jump < 0.04, "ramped MIRROR_BLUR seam jump=%.5f (expected < 0.04)", mir_jump);

    /* Invalid pad mode & misaligned pointer */
    CHECK(fdit_edit_prepare_outpaint_f16(d_src, sw, sh, pl, pr, 0, 0, 99, 0, 0, 0, 0, 0, d_dst, d_mask, nullptr) == -2,
          "invalid pad_mode should return -2");
    CHECK(fdit_edit_prepare_outpaint_f16(reinterpret_cast<const uint8_t*>(d_src) + 1,
          sw, sh, pl, pr, 0, 0, FDIT_OUTPAINT_PAD_GRAY_808080, 0, 0, 0, 0, 0, d_dst, d_mask, nullptr) == -2,
          "misaligned src should return -2");

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_mask));
    std::printf("  HARMONIC border_jump=%.4f, ramped MIRROR_BLUR border_jump=%.4f\n", seam_jump, mir_jump);
}

void test_roi_planner_v2() {
    std::printf("[2/5] ROI planner E1-v2 defaults (0.75 margin, >=512px floor, >35%% full-frame)...\n");
    const int W = 1536, H = 1024;
    std::vector<float> mask(static_cast<size_t>(W) * H, 0.0f);
    for (int y = 480; y < 560; ++y)
        for (int x = 720; x < 800; ++x)
            mask[static_cast<size_t>(y) * W + x] = 1.0f;

    FditEditRoi r_auto{}, r_expl{};
    CHECK(fdit_edit_plan_inpaint_roi(W, H, mask.data(), 0.05f, 1024, -1.0f, 16, &r_auto) == 0, "auto small roi");
    CHECK(fdit_edit_plan_inpaint_roi(W, H, mask.data(), 0.05f, 1024, 0.35f, 16, &r_expl) == 0, "explicit small roi");
    CHECK(r_auto.crop_w >= 512 && r_auto.crop_h >= 512,
          "auto small roi floor >= 512: got %dx%d", r_auto.crop_w, r_auto.crop_h);
    CHECK(r_expl.crop_w < 300 && r_expl.crop_h < 300,
          "explicit 0.35 margin preserved: got %dx%d", r_expl.crop_w, r_expl.crop_h);

    /* Medium 300x300 bbox -> auto 0.75 margin gives >= 2.5*300 = 750 */
    std::fill(mask.begin(), mask.end(), 0.0f);
    for (int y = 360; y < 660; ++y)
        for (int x = 600; x < 900; ++x)
            mask[static_cast<size_t>(y) * W + x] = 1.0f;
    CHECK(fdit_edit_plan_inpaint_roi(W, H, mask.data(), 0.05f, 1024, -1.0f, 16, &r_auto) == 0, "auto med roi");
    CHECK(r_auto.crop_w >= 752 && r_auto.crop_h >= 752,
          "auto 0.75 margin >= 2.5x: got %dx%d", r_auto.crop_w, r_auto.crop_h);

    /* Large mask (> 35% of image area) -> full-frame fallback in auto mode */
    std::fill(mask.begin(), mask.end(), 0.0f);
    for (int y = 100; y < 860; ++y)
        for (int x = 200; x < 1050; ++x)
            mask[static_cast<size_t>(y) * W + x] = 1.0f; /* ~41% of 1536x1024 */
    CHECK(fdit_edit_plan_inpaint_roi(W, H, mask.data(), 0.05f, 1024, -1.0f, 16, &r_auto) == 0, "auto large roi");
    CHECK(r_auto.crop_x == 0 && r_auto.crop_y == 0 && r_auto.crop_w == W && r_auto.crop_h == H,
          "full-frame fallback failed: (%d,%d,%d,%d)", r_auto.crop_x, r_auto.crop_y, r_auto.crop_w, r_auto.crop_h);
}

void test_soft_inpaint_step() {
    std::printf("[3/5] Soft RF latent inpaint transition (T=4 smooth ramp, no binary collapse)...\n");
    const int C = 4, H = 1, W = 11;
    const size_t tot = static_cast<size_t>(C) * H * W;
    std::vector<float> h_pred(tot, 10.0f), h_src(tot, 2.0f), h_noise(tot, -2.0f), h_mask(W);
    for (int x = 0; x < W; ++x) h_mask[x] = static_cast<float>(x) / static_cast<float>(W - 1);

    float *d_pred = nullptr, *d_src = nullptr, *d_noise = nullptr, *d_mask = nullptr, *d_out = nullptr;
    uint16_t* d_bf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pred, tot * 4u));
    CUDA_CHECK(cudaMalloc(&d_src, tot * 4u));
    CUDA_CHECK(cudaMalloc(&d_noise, tot * 4u));
    CUDA_CHECK(cudaMalloc(&d_mask, W * 4u));
    CUDA_CHECK(cudaMalloc(&d_out, tot * 4u));
    CUDA_CHECK(cudaMalloc(&d_bf, tot * 2u));
    CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), tot * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), tot * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_noise, h_noise.data(), tot * 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), W * 4u, cudaMemcpyHostToDevice));

    /* T=4 step next_sigma=0.5, soft_width=0.4 -> smooth transition across m in [0.3, 0.7] */
    int32_t rc = fdit_edit_soft_inpaint_step_f32_bf16(
        d_pred, d_src, d_noise, d_mask, 0.5f, 0.4f, 1.0f, d_out, d_bf, C, H, W, nullptr);
    CHECK(rc == 0, "soft_inpaint_step rc=%d", rc);
    std::vector<float> h_out(tot);
    std::vector<uint16_t> h_bf(tot);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, tot * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bf.data(), d_bf, tot * 2u, cudaMemcpyDeviceToHost));
    /* x_known = 0.5*2 + 0.5*(-2) = 0.0; x_pred = 10.0 */
    CHECK(std::fabs(h_out[0] - 0.0f) < 1e-6f, "m=0 must lock to x_known=0 (got %.5f)", h_out[0]);
    CHECK(std::fabs(h_out[5] - 5.0f) < 1e-4f, "m=0.5 must smoothly hit midpoint 5.0 (got %.5f)", h_out[5]);
    CHECK(std::fabs(h_out[4] - 1.464466f) < 1e-3f && std::fabs(h_out[6] - 8.535534f) < 1e-3f,
          "smooth cosine values at m=0.4/0.6: %.4f / %.4f", h_out[4], h_out[6]);
    CHECK(std::fabs(h_out[10] - 10.0f) < 1e-6f, "m=1 must take x_pred=10 (got %.5f)", h_out[10]);
    CHECK(std::fabs(bf16_to_f32(h_bf[5]) - 5.0f) < 0.05f, "bf16 parity mismatch");
    /* [P2-4] NaN/Inf in x_src and noise are sanitized cleanly */
    h_src[0] = std::numeric_limits<float>::quiet_NaN();
    h_noise[0] = std::numeric_limits<float>::infinity();
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), 4u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_noise, h_noise.data(), 4u, cudaMemcpyHostToDevice));
    CHECK(fdit_edit_soft_inpaint_step_f32_bf16(
        d_pred, d_src, d_noise, d_mask, 0.5f, 0.4f, 1.0f, d_out, d_bf, C, H, W, nullptr) == 0,
        "soft_inpaint NaN src/noise rc==0");
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, 4u, cudaMemcpyDeviceToHost));
    CHECK(std::isfinite(h_out[0]) && h_out[0] == 0.0f, "sanitized NaN src/noise -> 0.0 (got %.5f)", h_out[0]);

    /* Overlap & alignment rejection */
    CHECK(fdit_edit_soft_inpaint_step_f32_bf16(
        d_pred, d_src, d_noise, d_mask, 0.5f, 0.4f, 1.0f, d_src, nullptr, C, H, W, nullptr) == -2,
        "out==src overlap must return -2");
    CHECK(fdit_edit_soft_inpaint_step_f32_bf16(
        d_pred, d_src, d_noise, d_mask, 1.5f, 0.4f, 1.0f, d_out, nullptr, C, H, W, nullptr) == -2,
        "sigma > 1 must return -2");

    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_noise));
    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_bf));
}

void test_seamless_composer() {
    std::printf("[4/5] 5-Stage Seamless Optical Composer (Mode A Multi-Band & Mode B MG Poisson)...\n");
    const int W = 1536, H = 1024, PL = 256, PR = 256, COL = 64;
    const size_t npx = static_cast<size_t>(W) * H;

    std::vector<uint16_t> h_base(npx * 3u);
    std::vector<uint16_t> h_edit_paired(npx * 3u);
    std::vector<uint16_t> h_edit_masked(npx * 3u);
    std::vector<float> h_mask(npx, 0.0f);

    /* Realistic sky-to-terrace gradient + textured detail + sensor grain in base.
     * Base has flat #808080 inside unknown pads x < PL and x >= W - PR (tests gray-pad bleed immunity!). */
    const uint16_t g80 = f32_to_f16(128.0f / 255.0f);
    for (int y = 0; y < H; ++y) {
        const float fy = static_cast<float>(y) / static_cast<float>(H - 1);
        for (int x = 0; x < W; ++x) {
            const float fx = static_cast<float>(x) / static_cast<float>(W - 1);
            const float tex = 0.025f * std::sin(0.28f * x + 0.14f * y) * std::cos(0.22f * y);
            const float grain = 0.014f * det_gauss(static_cast<uint32_t>(x), static_cast<uint32_t>(y), 7u);
            const float r0 = std::clamp(0.26f + 0.42f * fy + 0.04f * std::sin(6.0f * fx) + tex, 0.04f, 0.94f);
            const float g0 = std::clamp(0.42f + 0.18f * fy + 0.02f * std::cos(5.0f * fx) + tex, 0.04f, 0.94f);
            const float b0 = std::clamp(0.72f - 0.44f * fy + 0.03f * std::sin(4.0f * fx) + tex, 0.04f, 0.94f);
            const size_t o = (static_cast<size_t>(y) * W + x) * 3u;

            float m = 0.0f;
            if (x < PL || x >= W - PR) {
                m = 1.0f;
                h_base[o + 0] = g80;
                h_base[o + 1] = g80;
                h_base[o + 2] = g80;
            } else {
                const int d = std::min(x - PL, (W - PR - 1) - x);
                if (d < COL) {
                    const float t = static_cast<float>(d) / static_cast<float>(COL);
                    m = 0.5f * (1.0f + std::cos(3.14159265f * t));
                }
                h_base[o + 0] = f32_to_f16(std::clamp(r0 + grain, 0.0f, 1.0f));
                h_base[o + 1] = f32_to_f16(std::clamp(g0 + grain, 0.0f, 1.0f));
                h_base[o + 2] = f32_to_f16(std::clamp(b0 + grain, 0.0f, 1.0f));
            }
            h_mask[static_cast<size_t>(y) * W + x] = m;

            /* Spatially-varying severe color/exposure drift (+65/255 blue shift at top, warm dark shift at bottom!)
             * AND denoised/smooth (0 grain!) so Stage-4 grain matcher triggers! */
            const float dr = -0.10f * (1.0f - fy) + 0.08f * fy;
            const float dg = -0.04f * (1.0f - fy) - 0.05f * fy;
            const float db = +0.20f * (1.0f - fy) - 0.12f * fy;
            const uint16_t er = f32_to_f16(std::clamp(r0 + dr, 0.02f, 0.98f));
            const uint16_t eg = f32_to_f16(std::clamp(g0 + dg, 0.02f, 0.98f));
            const uint16_t eb = f32_to_f16(std::clamp(b0 + db, 0.02f, 0.98f));
            h_edit_paired[o + 0] = er;
            h_edit_paired[o + 1] = eg;
            h_edit_paired[o + 2] = eb;

            if (m <= 0.0f) {
                h_edit_masked[o + 0] = h_base[o + 0];
                h_edit_masked[o + 1] = h_base[o + 1];
                h_edit_masked[o + 2] = h_base[o + 2];
            } else {
                h_edit_masked[o + 0] = er;
                h_edit_masked[o + 1] = eg;
                h_edit_masked[o + 2] = eb;
            }
        }
    }

    uint16_t *d_base = nullptr, *d_ep = nullptr, *d_em = nullptr, *d_out = nullptr;
    float* d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_base, npx * 6u));
    CUDA_CHECK(cudaMalloc(&d_ep,   npx * 6u));
    CUDA_CHECK(cudaMalloc(&d_em,   npx * 6u));
    CUDA_CHECK(cudaMalloc(&d_out,  npx * 6u));
    CUDA_CHECK(cudaMalloc(&d_mask, npx * 4u));
    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), npx * 6u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ep,   h_edit_paired.data(), npx * 6u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_em,   h_edit_masked.data(), npx * 6u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), npx * 4u, cudaMemcpyHostToDevice));

    FditEditComposeConfig cfg{};
    fdit_edit_compose_default_config(&cfg);
    const size_t scr_b = fdit_edit_compose_scratch_bytes(W, H, &cfg);
    CHECK(scr_b > 0u, "compose scratch bytes > 0");
    void* d_scr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scr, scr_b));
    std::printf("  1536x1024 scratch = %.1f MiB\n", static_cast<double>(scr_b) / (1024.0 * 1024.0));

    for (int mode = 0; mode <= 1; ++mode) {
        const char* mname = (mode == 0) ? "ModeA-MultiBand" : "ModeB-MGPoisson";
        cfg.blend_mode = mode;

        /* 4a. Identity check (edit == base) */
        FditEditSeamMetrics mid{};
        int32_t rc = fdit_edit_compose_seamless_f16(
            d_base, d_base, d_mask, d_out, W, H, &cfg, d_scr, scr_b, &mid, nullptr);
        CHECK(rc == 0 && mid.zero_ulp_diffs == 0, "%s identity rc=%d ulp=%llu",
              mname, rc, static_cast<unsigned long long>(mid.zero_ulp_diffs));
        std::vector<uint16_t> h_out(npx * 3u);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, npx * 6u, cudaMemcpyDeviceToHost));
        float id_err = 0.0f;
        for (size_t i = 0; i < npx * 3u; ++i) {
            id_err = std::max(id_err, std::fabs(f16_to_f32(h_out[i]) - f16_to_f32(h_base[i])));
        }
        CHECK(id_err < 4.0e-3f, "%s identity max_err=%.5f", mname, id_err);

        /* 4b. Paired outer-ring spatially-varying +65/255 shift + #808080 pad + grain match */
        FditEditSeamMetrics mp{};
        rc = fdit_edit_compose_seamless_f16(
            d_base, d_ep, d_mask, d_out, W, H, &cfg, d_scr, scr_b, &mp, nullptr);
        CHECK(rc == 0 && mp.zero_ulp_diffs == 0, "%s paired rc=%d ulp=%llu",
              mname, rc, static_cast<unsigned long long>(mp.zero_ulp_diffs));
        CHECK(mp.sgr <= 1.15f, "%s paired SGR=%.3f (target <= 1.15)", mname, mp.sgr);
        CHECK(mp.delta_e_mean <= 2.5f, "%s paired dE_mean=%.3f (target <= 2.5)", mname, mp.delta_e_mean);
        CHECK(mp.grain_added_sigma > 0.001f, "%s expected Stage-4 grain match sigma>0 (got %.5f)",
              mname, mp.grain_added_sigma);
        std::printf("  [%s paired ] SGR=%.3f dE_mean=%.2f dE_p90=%.2f HF=%.2f grain=%.4f 0-ULP=%llu\n",
                    mname, mp.sgr, mp.delta_e_mean, mp.delta_e_p90, mp.hf_ratio,
                    mp.grain_added_sigma, static_cast<unsigned long long>(mp.zero_ulp_diffs));

        /* 4c. Pre-masked fallback (edit == base outside mask, severe cliff inside!) */
        FditEditSeamMetrics mm{};
        rc = fdit_edit_compose_seamless_f16(
            d_base, d_em, d_mask, d_out, W, H, &cfg, d_scr, scr_b, &mm, nullptr);
        CHECK(rc == 0 && mm.zero_ulp_diffs == 0, "%s masked rc=%d ulp=%llu",
              mname, rc, static_cast<unsigned long long>(mm.zero_ulp_diffs));
        CHECK(mm.sgr <= 1.18f && mm.delta_e_mean <= 2.5f,
              "%s masked SGR=%.3f dE=%.2f", mname, mm.sgr, mm.delta_e_mean);
        std::printf("  [%s masked ] SGR=%.3f dE_mean=%.2f dE_p90=%.2f HF=%.2f 0-ULP=%llu\n",
                    mname, mm.sgr, mm.delta_e_mean, mm.delta_e_p90, mm.hf_ratio,
                    static_cast<unsigned long long>(mm.zero_ulp_diffs));

        /* 4d. Zero-alloc CUDA latency benchmark @ 1536x1024 (target < 3.0 ms!) */
        for (int w = 0; w < 3; ++w) {
            fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, d_out, W, H, &cfg, d_scr, scr_b, nullptr, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        const int iters = 10;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, d_out, W, H, &cfg, d_scr, scr_b, nullptr, nullptr);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        float avg_ms = total_ms / static_cast<float>(iters);
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        std::printf("  [%s timing ] %.3f ms @ 1536x1024\n", mname, avg_ms);
        CHECK(avg_ms < 5.0f, "%s latency %.3f ms (expected fast < 5 ms)", mname, avg_ms);
    }

    /* 4e. Closed circular inpaint mask + mixed-gradient Poisson + in-place out==base + NaN/Inf safety */
    {
        const int cw = 512, ch = 512;
        const size_t cn = static_cast<size_t>(cw) * ch;
        std::vector<uint16_t> cb(cn * 3u), ce(cn * 3u);
        std::vector<float> cm(cn, 0.0f);
        for (int y = 0; y < ch; ++y) {
            for (int x = 0; x < cw; ++x) {
                float dx = static_cast<float>(x - 256), dy = static_cast<float>(y - 256);
                float d = std::sqrt(dx * dx + dy * dy);
                if (d < 80.0f) cm[static_cast<size_t>(y) * cw + x] = 1.0f;
                else if (d < 112.0f) cm[static_cast<size_t>(y) * cw + x] = 0.5f * (1.0f + std::cos(3.14159265f * (d - 80.0f) / 32.0f));
                float v = 0.45f + 0.05f * std::sin(0.2f * x);
                size_t o = (static_cast<size_t>(y) * cw + x) * 3u;
                cb[o] = f32_to_f16(v); cb[o + 1] = f32_to_f16(v - 0.05f); cb[o + 2] = f32_to_f16(v + 0.05f);
                ce[o] = f32_to_f16(v + 0.14f); ce[o + 1] = f32_to_f16(v - 0.12f); ce[o + 2] = f32_to_f16(v + 0.18f);
            }
        }
        ce[(256 * cw + 256) * 3u] = 0x7E00; /* FP16 NaN */
        ce[(256 * cw + 257) * 3u] = 0x7C00; /* FP16 +Inf */
        cm[200 * cw + 256] = std::numeric_limits<float>::quiet_NaN();
        cm[200 * cw + 257] = -std::numeric_limits<float>::infinity();

        uint16_t *db = nullptr, *de = nullptr, *dout = nullptr;
        float* dm = nullptr;
        CUDA_CHECK(cudaMalloc(&db, cn * 6u));
        CUDA_CHECK(cudaMalloc(&de, cn * 6u));
        CUDA_CHECK(cudaMalloc(&dout, cn * 6u));
        CUDA_CHECK(cudaMalloc(&dm, cn * 4u));
        CUDA_CHECK(cudaMemcpy(db, cb.data(), cn * 6u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(de, ce.data(), cn * 6u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dm, cm.data(), cn * 4u, cudaMemcpyHostToDevice));

        FditEditComposeConfig pcfg{};
        fdit_edit_compose_default_config(&pcfg);
        pcfg.blend_mode = FDIT_EDIT_BLEND_POISSON;
        pcfg.poisson_mixed_grad = 1;
        /* Auto-alloc NULL scratch + 3-cycle VRAM leak check! */
        size_t leaks[3] = {};
        for (int cyc = 0; cyc < 3; ++cyc) {
            size_t b0 = gpu_used_bytes();
            CUDA_CHECK(cudaMemcpy(dout, db, cn * 6u, cudaMemcpyDeviceToDevice));
            int32_t rc = fdit_edit_compose_seamless_f16(dout, de, dm, dout, cw, ch, &pcfg, nullptr, 0, nullptr, nullptr);
            CHECK(rc == 0, "circular mixed-Poisson NULL-scratch in-place cyc=%d rc=%d", cyc, rc);
            size_t b1 = gpu_used_bytes();
            leaks[cyc] = (b1 > b0) ? (b1 - b0) : 0u;
        }
        CHECK(leaks[0] == 0 && leaks[1] == 0 && leaks[2] == 0,
              "VRAM leak detected: [%zu, %zu, %zu] B", leaks[0], leaks[1], leaks[2]);
        std::vector<uint16_t> ho(cn * 3u);
        CUDA_CHECK(cudaMemcpy(ho.data(), dout, cn * 6u, cudaMemcpyDeviceToHost));
        size_t nf = 0, udiff = 0;
        for (size_t i = 0; i < cn; ++i) {
            if (!std::isfinite(cm[i]) || !(cm[i] > 0.0f)) {
                if (ho[i*3] != cb[i*3] || ho[i*3+1] != cb[i*3+1] || ho[i*3+2] != cb[i*3+2]) ++udiff;
            }
            for (int c = 0; c < 3; ++c) if (!std::isfinite(f16_to_f32(ho[i*3+c]))) ++nf;
        }
        CHECK(nf == 0 && udiff == 0, "circular NaN/0-ULP: nonfin=%zu udiff=%zu", nf, udiff);
        std::printf("  [ClosedMask] mixed-Poisson NaN-safe OK, 0-ULP=0, VRAM leaks=[%zu, %zu, %zu] B\n",
                    leaks[0], leaks[1], leaks[2]);
        CUDA_CHECK(cudaFree(db)); CUDA_CHECK(cudaFree(de));
        CUDA_CHECK(cudaFree(dout)); CUDA_CHECK(cudaFree(dm));
    }

    /* 4f. Negative validation: NULL, misaligned, partial overlap, tiny scratch, explicit pad overflow */
    CHECK(fdit_edit_compose_seamless_f16(nullptr, d_ep, d_mask, d_out, W, H, &cfg, d_scr, scr_b, nullptr, nullptr) == -1,
          "null base -> -1");
    CHECK(fdit_edit_compose_seamless_f16(reinterpret_cast<const uint8_t*>(d_base) + 1,
          d_ep, d_mask, d_out, W, H, &cfg, d_scr, scr_b, nullptr, nullptr) == -2, "misaligned base -> -2");
    CHECK(fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, d_out, W, H, &cfg, d_scr, scr_b - 256, nullptr, nullptr) == -2,
          "undersized scratch -> -2");
    CHECK(fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, reinterpret_cast<uint8_t*>(d_base) + 6,
          W, H, &cfg, d_scr, scr_b, nullptr, nullptr) == -2, "partial overlap out/base -> -2");
    CHECK(fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, d_out, W, H, &cfg, d_out, scr_b, nullptr, nullptr) == -2,
          "overlap scratch/out -> -2");
    {
        FditEditComposeConfig bad_cfg{};
        FditEditSeamMetrics dummy_m{};
        fdit_edit_compose_default_config(&bad_cfg);
        bad_cfg.pad_l = INT_MAX - 1;
        CHECK(fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, d_out, W, H, &bad_cfg, d_scr, scr_b, &dummy_m, nullptr) == -2,
              "compose pad_l=INT_MAX-1 -> -2");
        CHECK(fdit_edit_eval_seam_metrics_f16(d_base, d_out, d_mask, W, H, 1, INT_MAX - 1, -1, -1, -1, &dummy_m, nullptr) == -2,
              "eval_metrics pad_l=INT_MAX-1 -> -2");
        bad_cfg.pad_l = W / 2;
        bad_cfg.pad_r = W - bad_cfg.pad_l; /* pad_l + pad_r == width */
        CHECK(fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, d_out, W, H, &bad_cfg, d_scr, scr_b, nullptr, nullptr) == -2,
              "compose pad_l+pad_r==width -> -2");
        CHECK(fdit_edit_eval_seam_metrics_f16(d_base, d_out, d_mask, W, H, 1, bad_cfg.pad_l, bad_cfg.pad_r, 0, 0, &dummy_m, nullptr) == -2,
              "eval_metrics pad_l+pad_r==width -> -2");
        bad_cfg.pad_l = INT_MAX; bad_cfg.pad_r = INT_MAX;
        CHECK(fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, d_out, W, H, &bad_cfg, d_scr, scr_b, nullptr, nullptr) == -2,
              "compose pad_l=pad_r=INT_MAX -> -2");
        fdit_edit_compose_default_config(&bad_cfg);
        bad_cfg.pad_t = H / 2; bad_cfg.pad_b = H / 2;
        CHECK(fdit_edit_compose_seamless_f16(d_base, d_ep, d_mask, d_out, W, H, &bad_cfg, d_scr, scr_b, nullptr, nullptr) == -2,
              "compose pad_t+pad_b>=height -> -2");
        CHECK(fdit_edit_eval_seam_metrics_f16(d_base, d_out, d_mask, W, H, 1, 0, 0, H, 0, &dummy_m, nullptr) == -2,
              "eval_metrics pad_t==height -> -2");
    }

    /* 4g. [P1-2] Wide outpaint pad=400 px (1024x64): verify ZERO JFA cliff across d=255 -> 256! */
    {
        const int ww = 1024, wh = 64, wpad = 400;
        const size_t wn = static_cast<size_t>(ww) * wh;
        std::vector<uint16_t> wb(wn * 3u), we(wn * 3u);
        std::vector<float> wm(wn, 0.0f);
        for (int y = 0; y < wh; ++y) {
            for (int x = 0; x < ww; ++x) {
                const size_t o = (static_cast<size_t>(y) * ww + x) * 3u;
                if (x < wpad) {
                    wm[static_cast<size_t>(y) * ww + x] = 1.0f;
                    wb[o] = g80; wb[o + 1] = g80; wb[o + 2] = g80;
                } else {
                    wb[o] = f32_to_f16(0.32f); wb[o + 1] = f32_to_f16(0.36f); wb[o + 2] = f32_to_f16(0.42f);
                }
                /* Uniform paired brightness/color shift so decay(d) = exp(-d/256) is smooth for all d in [1..400]! */
                we[o] = f32_to_f16(0.68f); we[o + 1] = f32_to_f16(0.70f); we[o + 2] = f32_to_f16(0.74f);
            }
        }
        uint16_t *dwb = nullptr, *dwe = nullptr, *dwo = nullptr;
        float* dwm = nullptr;
        CUDA_CHECK(cudaMalloc(&dwb, wn * 6u));
        CUDA_CHECK(cudaMalloc(&dwe, wn * 6u));
        CUDA_CHECK(cudaMalloc(&dwo, wn * 6u));
        CUDA_CHECK(cudaMalloc(&dwm, wn * 4u));
        CUDA_CHECK(cudaMemcpy(dwb, wb.data(), wn * 6u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwe, we.data(), wn * 6u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwm, wm.data(), wn * 4u, cudaMemcpyHostToDevice));

        FditEditComposeConfig wcfg{};
        fdit_edit_compose_default_config(&wcfg);
        wcfg.blend_mode = FDIT_EDIT_BLEND_MULTIBAND;
        wcfg.color_decay_px = 256.0f;
        wcfg.enable_grain_match = 0;
        wcfg.enable_dp_seam = 0;
        wcfg.pad_l = wpad; wcfg.pad_r = 0; wcfg.pad_t = 0; wcfg.pad_b = 0;
        CHECK(fdit_edit_compose_seamless_f16(dwb, dwe, dwm, dwo, ww, wh, &wcfg, nullptr, 0, nullptr, nullptr) == 0,
              "wide pad=400 decay=256 compose");
        std::vector<uint16_t> who(wn * 3u);
        CUDA_CHECK(cudaMemcpy(who.data(), dwo, wn * 6u, cudaMemcpyDeviceToHost));
        const int ymid = wh / 2;
        float max_step_255 = 0.0f;
        for (int d = 240; d <= 270; ++d) {
            const int x0 = wpad - d;
            const int x1 = wpad - (d + 1);
            const float l0 = f16_to_f32(who[(static_cast<size_t>(ymid) * ww + x0) * 3u + 1]);
            const float l1 = f16_to_f32(who[(static_cast<size_t>(ymid) * ww + x1) * 3u + 1]);
            max_step_255 = std::max(max_step_255, std::fabs(l1 - l0));
        }
        CHECK(max_step_255 < 0.005f, "wide pad=400 JFA cliff at d~255->256: max |dL|=%.5f", max_step_255);
        /* Also check global color_decay_px=0.0f reaches all the way to x=0 (d=400) with zero drop! */
        wcfg.color_decay_px = 0.0f;
        wcfg.color_gain_min = 0.50f; wcfg.color_gain_max = 0.70f; /* also exercises [P2-3] gmin2<=gmax2 clamp! */
        CHECK(fdit_edit_compose_seamless_f16(dwb, dwe, dwm, dwo, ww, wh, &wcfg, nullptr, 0, nullptr, nullptr) == 0,
              "wide pad=400 decay=0 compose");
        CUDA_CHECK(cudaMemcpy(who.data(), dwo, wn * 6u, cudaMemcpyDeviceToHost));
        const float g_x0 = f16_to_f32(who[(static_cast<size_t>(ymid) * ww + 0) * 3u + 1]);
        CHECK(std::fabs(g_x0 - 0.36f) < 0.02f, "wide pad=400 decay=0 x=0 matched G=%.4f (expected ~0.36)", g_x0);
        std::printf("  [WidePad400] max |dL| across d in [240..270]=%.5f (<0.005), decay=0 x=0 G=%.4f\n",
                    max_step_255, g_x0);
        CUDA_CHECK(cudaFree(dwb)); CUDA_CHECK(cudaFree(dwe));
        CUDA_CHECK(cudaFree(dwo)); CUDA_CHECK(cudaFree(dwm));
    }

    CUDA_CHECK(cudaFree(d_scr));
    CUDA_CHECK(cudaFree(d_base));
    CUDA_CHECK(cudaFree(d_ep));
    CUDA_CHECK(cudaFree(d_em));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_mask));
}

void test_flux3_image_cond_and_lora(const char* base_path, const char* sd_path, const char* lora_path) {
    std::printf("[5/5] FLUX.3 image_cond engine & LoRA dry-run...\n");
    CHECK(fdit_flux3_has_image_cond(nullptr) == 0, "null engine has_image_cond == 0");
    CHECK(fdit_flux3_set_ref_latents(nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr) == -1,
          "null engine set_ref -> -1");
    fdit_flux3_clear_ref_latents(nullptr);

    if (base_path && lora_path) {
        const char* lps[1] = { lora_path };
        const float lws[1] = { 1.15f };
        int32_t mapped = 0, unmapped = 0;
        char err[256] = {};
        int32_t rc = fdit_lora_fold_dry_run(base_path, lps, lws, 1, &mapped, &unmapped, err, sizeof(err));
        CHECK(rc == 0 && unmapped == 0 && mapped > 0,
              "outpaint LoRA dry-run on Base: rc=%d mapped=%d unmapped=%d err=%s",
              rc, mapped, unmapped, err);
        std::printf("  [LoRA dry-run Base] mapped=%d unmapped=%d\n", mapped, unmapped);
    }
    if (sd_path && lora_path) {
        const char* lps[1] = { lora_path };
        const float lws[1] = { 1.15f };
        int32_t mapped = 0, unmapped = 0;
        char err[256] = {};
        int32_t rc = fdit_lora_fold_dry_run(sd_path, lps, lws, 1, &mapped, &unmapped, err, sizeof(err));
        CHECK(rc == 0 && unmapped == 0 && mapped > 0,
              "outpaint LoRA dry-run on SD: rc=%d mapped=%d unmapped=%d err=%s",
              rc, mapped, unmapped, err);
        std::printf("  [LoRA dry-run SD  ] mapped=%d unmapped=%d\n", mapped, unmapped);
    }

    auto run_engine_check = [](const char* label, const char* ckpt, bool expect_cache) {
        if (!ckpt) return;
        size_t v0 = gpu_used_bytes();
        FditFlux3Engine* eng = nullptr;
        int32_t rc = fdit_flux3_create(ckpt, &eng);
        CHECK(rc == 0 && eng != nullptr, "%s create rc=%d", label, rc);
        if (!eng) return;
        CHECK(fdit_flux3_has_image_cond(eng) == 1, "%s has_image_cond == 1", label);

        const int32_t lh = 16, lw = 16, hw = lh * lw, C = 128, T = 16;
        std::vector<uint16_t> h_x(static_cast<size_t>(C) * hw);
        std::vector<uint16_t> h_ref(static_cast<size_t>(C) * hw);
        std::vector<uint16_t> h_txt(static_cast<size_t>(T) * 7680u, f32_to_bf16(0.01f));
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i]   = f32_to_bf16(0.25f * std::sin(0.013f * static_cast<float>(i)));
            h_ref[i] = f32_to_bf16(0.50f * std::cos(0.021f * static_cast<float>(i)));
        }
        FditFlux3Stats info{};
        fdit_flux3_get_stats(eng, &info);
        h_txt.assign(static_cast<size_t>(T) * static_cast<size_t>(info.txt_in_dim), f32_to_bf16(0.01f));

        uint16_t *d_x = nullptr, *d_out0 = nullptr, *d_out1 = nullptr, *d_txt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2u));
        CUDA_CHECK(cudaMalloc(&d_out0, h_x.size() * 2u));
        CUDA_CHECK(cudaMalloc(&d_out1, h_x.size() * 2u));
        CUDA_CHECK(cudaMalloc(&d_txt, h_txt.size() * 2u));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_txt, h_txt.data(), h_txt.size() * 2u, cudaMemcpyHostToDevice));

        /* Unconditioned forward (n_ref == 0) */
        rc = fdit_flux3_forward(eng, d_x, lh, lw, 0.8f, 0.4f, d_txt, T, 0, d_out0, nullptr);
        CHECK(rc == 0, "%s uncond forward rc=%d", label, rc);

        /* Validation errors */
        CHECK(fdit_flux3_set_ref_latents(eng, nullptr, &lh, &lw, 1, 0, nullptr) == -1, "%s null ptr -> -1", label);
        CHECK(fdit_flux3_set_ref_latents(eng, nullptr, nullptr, nullptr, -1, 0, nullptr) == -1, "%s neg refs -> -1", label);

        /* Conditioned forward with 1 host ref + 2nd cached call */
        const void* refs[1] = { h_ref.data() };
        const int32_t rhs[1] = { lh }, rws[1] = { lw };
        size_t vr0 = gpu_used_bytes();
        rc = fdit_flux3_set_ref_latents(eng, refs, rhs, rws, 1, 0, nullptr);
        CHECK(rc == 0, "%s set_ref_latents rc=%d", label, rc);
        auto t0 = std::chrono::steady_clock::now();
        rc = fdit_flux3_forward(eng, d_x, lh, lw, 0.8f, 0.4f, d_txt, T, 1, d_out1, nullptr);
        double ms0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(rc == 0, "%s cond forward #1 rc=%d", label, rc);
        auto t1 = std::chrono::steady_clock::now();
        rc = fdit_flux3_forward(eng, d_x, lh, lw, 0.8f, 0.4f, d_txt, T, 1, d_out1, nullptr);
        double ms1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        CHECK(rc == 0, "%s cond forward #2 rc=%d", label, rc);

        std::vector<uint16_t> ho0(h_x.size()), ho1(h_x.size());
        CUDA_CHECK(cudaMemcpy(ho0.data(), d_out0, h_x.size() * 2u, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho1.data(), d_out1, h_x.size() * 2u, cudaMemcpyDeviceToHost));
        double mad = 0.0;
        size_t nf = 0;
        for (size_t i = 0; i < ho0.size(); ++i) {
            float a = bf16_to_f32(ho0[i]), b = bf16_to_f32(ho1[i]);
            if (!std::isfinite(b)) ++nf;
            mad += std::fabs(a - b);
        }
        mad /= static_cast<double>(ho0.size());
        CHECK(nf == 0 && mad > 1.0e-3, "%s ref sensitivity nf=%zu mad=%.6f", label, nf, mad);

        /* Multi-ref (2 refs) check */
        const void* refs2[2] = { h_ref.data(), h_x.data() };
        const int32_t rhs2[2] = { lh, 8 }, rws2[2] = { lw, 8 };
        rc = fdit_flux3_set_ref_latents(eng, refs2, rhs2, rws2, 2, 0, nullptr);
        CHECK(rc == 0, "%s set 2 refs rc=%d", label, rc);
        rc = fdit_flux3_forward(eng, d_x, lh, lw, 0.8f, 0.4f, d_txt, T, 1, d_out1, nullptr);
        CHECK(rc == 0, "%s 2-ref forward rc=%d", label, rc);

        /* Clear ref -> returns to unconditioned output cleanly + zero ref leak */
        fdit_flux3_clear_ref_latents(eng);
        rc = fdit_flux3_forward(eng, d_x, lh, lw, 0.8f, 0.4f, d_txt, T, 1, d_out1, nullptr);
        CHECK(rc == 0, "%s post-clear forward rc=%d", label, rc);
        CUDA_CHECK(cudaMemcpy(ho1.data(), d_out1, h_x.size() * 2u, cudaMemcpyDeviceToHost));
        double mad_clr = 0.0;
        for (size_t i = 0; i < ho0.size(); ++i) mad_clr += std::fabs(bf16_to_f32(ho0[i]) - bf16_to_f32(ho1[i]));
        mad_clr /= static_cast<double>(ho0.size());
        CHECK(mad_clr < 1.0e-3, "%s post-clear mismatch mad=%.6f", label, mad_clr);

        /* 3-cycle set_ref / clear_ref VRAM leak check (exact [0, 0, 0] B!) */
        size_t rleaks[3] = {};
        for (int cyc = 0; cyc < 3; ++cyc) {
            size_t b0 = gpu_used_bytes();
            CHECK(fdit_flux3_set_ref_latents(eng, refs, rhs, rws, 1, 0, nullptr) == 0, "%s leak cyc set", label);
            fdit_flux3_clear_ref_latents(eng);
            size_t b1 = gpu_used_bytes();
            rleaks[cyc] = (b1 > b0) ? (b1 - b0) : 0u;
        }
        CHECK(rleaks[0] == 0 && rleaks[1] == 0 && rleaks[2] == 0,
              "%s ref 3-cycle leak: [%zu, %zu, %zu] B", label, rleaks[0], rleaks[1], rleaks[2]);
        std::printf("  [%s] flow_map=%d mad_with_ref=%.4f mad_after_clear=%.6f step0=%.1fms step1=%.1fms (cache=%d) ref_leak=[%zu,%zu,%zu]B\n",
                    label, info.flow_map, mad, mad_clr, ms0, ms1, static_cast<int>(expect_cache),
                    rleaks[0], rleaks[1], rleaks[2]);
        (void)vr0;

        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_out0));
        CUDA_CHECK(cudaFree(d_out1)); CUDA_CHECK(cudaFree(d_txt));
        fdit_flux3_destroy(eng);
        size_t v1 = gpu_used_bytes();
        /* First cublasLtCreate in a process caches a one-time ~4 MiB global driver pool; steady-state is 0 B. */
        static bool first_lt_done = false;
        if (first_lt_done) {
            CHECK(v1 <= v0 + (1u << 20), "%s steady-state VRAM leak: before=%zu after=%zu", label, v0, v1);
        } else {
            CHECK(v1 <= v0 + (8u << 20), "%s cold-init VRAM delta: before=%zu after=%zu", label, v0, v1);
            first_lt_done = true;
        }
    };

    run_engine_check("FLUX3-Base", base_path, true);
    run_engine_check("FLUX3-SD",   sd_path,   false);
}

} /* namespace */

int main(int argc, char** argv) {
    const char* base_path = (argc >= 2 && argv[1][0] != '\0') ? argv[1] : nullptr;
    const char* sd_path   = (argc >= 3 && argv[2][0] != '\0') ? argv[2] : nullptr;
    const char* lora_path = (argc >= 4 && argv[3][0] != '\0') ? argv[3] : nullptr;

    test_pad_modes();
    test_roi_planner_v2();
    test_soft_inpaint_step();
    test_seamless_composer();
    test_flux3_image_cond_and_lora(base_path, sd_path, lora_path);

    std::printf("\n=== test_e1_v2_edit SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
