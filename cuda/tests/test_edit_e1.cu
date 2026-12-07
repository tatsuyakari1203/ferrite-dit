/*
 * Ferrite-DiT Phase E1 Standalone Verification & Benchmark Suite
 *
 * Covers all 18 Phase E1 FDIT_API exports:
 *   - 7 in fdit_edit_ops.h (ROI planner, crop+resize, dilate+feather, outpaint pad,
 *     Laplacian scratch, multi-band Laplacian pyramid blend, ROI paste-back blend)
 *   - 11 in fdit_alpha_decoder.h (AlphaAnything BlockTriangularAlphaDecoder create/info/run/
 *     ea_score_to_alpha/destroy, premultiply, unpremultiply, defringe, checkerboard,
 *     RGBA8 packer, RGBA16 packer)
 *
 * Pure C++/CUDA test — zero external test framework dependencies.
 */
#include "fdit_edit_ops.h"
#include "fdit_alpha_decoder.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_COND(cond, fmt, ...)                                                   \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                             \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

#define CUDA_OK(call)                                                                \
    do {                                                                             \
        cudaError_t _e = (call);                                                     \
        if (_e != cudaSuccess) {                                                     \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__,          \
                         __LINE__, #call, cudaGetErrorString(_e));                   \
            ++g_failures;                                                            \
            return;                                                                  \
        }                                                                            \
    } while (0)

static inline uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

static inline float f16_bits_to_f32(uint16_t b) {
    __half_raw r;
    r.x = b;
    return __half2float(__half(r));
}

static inline double measure_ms_median(int warmup, int iters, cudaStream_t stream,
                                       void (*fn)(void*), void* ctx) {
    for (int i = 0; i < warmup; ++i) fn(ctx);
    cudaStreamSynchronize(stream);
    std::vector<double> times;
    times.reserve(iters);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        fn(ctx);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(static_cast<double>(ms));
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static inline size_t query_free_vram() {
    cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return free_b;
}

/* ---- 1. ROI Planner Tests ---- */
void test_roi_planner() {
    std::printf("[TEST] fdit_edit_plan_inpaint_roi...\n");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    FditEditRoi roi{};
    // Null checks
    CHECK_COND(fdit_edit_plan_inpaint_roi(64, 64, nullptr, 0.05f, 1024, 0.35f, 16, &roi) < 0,
               "expected error on null mask");
    std::vector<float> mask(1000 * 750, 0.0f);
    CHECK_COND(fdit_edit_plan_inpaint_roi(1000, 750, mask.data(), 0.05f, 1024, 0.35f, 16, nullptr) < 0,
               "expected error on null out_roi");
    CHECK_COND(fdit_edit_plan_inpaint_roi(0, 750, mask.data(), 0.05f, 1024, 0.35f, 16, &roi) < 0,
               "expected error on zero width");

    // Empty mask
    int32_t rc = fdit_edit_plan_inpaint_roi(1000, 750, mask.data(), 0.05f, 1024, 0.35f, 16, &roi);
    CHECK_COND(rc == 0 && roi.has_mask == 0, "empty mask: rc=%d has_mask=%d", rc, roi.has_mask);

    // NaN / Inf only mask
    std::fill(mask.begin(), mask.end(), qnan);
    mask[123] = pinf;
    mask[456] = -pinf;
    rc = fdit_edit_plan_inpaint_roi(1000, 750, mask.data(), 0.05f, 1024, 0.35f, 16, &roi);
    CHECK_COND(rc == 0 && roi.has_mask == 0, "nan/inf mask: rc=%d has_mask=%d", rc, roi.has_mask);

    auto validate_roi = [&](const char* label, int W, int H, int x0, int y0, int x1, int y1) {
        std::vector<float> m(static_cast<size_t>(W) * H, 0.0f);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x)
                m[static_cast<size_t>(y) * W + x] = 1.0f;
        m[0] = (x0 == 0 && y0 == 0) ? 1.0f : qnan; // stray NaN outside mask
        FditEditRoi r{};
        int32_t e = fdit_edit_plan_inpaint_roi(W, H, m.data(), 0.05f, 1024, 0.35f, 16, &r);
        CHECK_COND(e == 0 && r.has_mask == 1, "%s: e=%d has_mask=%d", label, e, r.has_mask);
        CHECK_COND(r.mask_x0 == x0 && r.mask_y0 == y0 && r.mask_x1 == x1 && r.mask_y1 == y1,
                   "%s: bbox (%d,%d,%d,%d) != (%d,%d,%d,%d)",
                   label, r.mask_x0, r.mask_y0, r.mask_x1, r.mask_y1, x0, y0, x1, y1);
        CHECK_COND(r.crop_x >= 0 && r.crop_y >= 0 && r.crop_w > 0 && r.crop_h > 0 &&
                   r.crop_x + r.crop_w <= W && r.crop_y + r.crop_h <= H,
                   "%s: crop out of bounds (%d,%d,%d,%d) in %dx%d",
                   label, r.crop_x, r.crop_y, r.crop_w, r.crop_h, W, H);
        CHECK_COND(r.crop_x <= x0 && r.crop_y <= y0 &&
                   r.crop_x + r.crop_w >= x1 && r.crop_y + r.crop_h >= y1,
                   "%s: crop does not cover mask", label);
        CHECK_COND((r.work_w % 16) == 0 && (r.work_h % 16) == 0 &&
                   r.work_w >= 16 && r.work_h >= 16,
                   "%s: work dims %dx%d not 16-aligned", label, r.work_w, r.work_h);
        CHECK_COND(r.scale_x > 0.0f && r.scale_y > 0.0f &&
                   std::isfinite(r.scale_x) && std::isfinite(r.scale_y),
                   "%s: invalid scales", label);
    };

    validate_roi("tiny_4x4", 1000, 750, 500, 370, 504, 374);
    validate_roi("top_left", 1000, 750, 0, 0, 40, 32);
    validate_roi("bot_right", 1000, 750, 960, 710, 1000, 750);
    validate_roi("strip_10to1", 1024, 1024, 100, 500, 900, 580);
    validate_roi("full_image", 1000, 750, 0, 0, 1000, 750);
    validate_roi("small_img", 12, 10, 2, 2, 8, 7);
    std::printf("  [PASS] ROI planner (empty, NaN/Inf, tiny, corners, 10:1 strip, full, non-16)\n");
}

/* ---- 2. Mask Dilation + Feather Tests ---- */
void test_feather_mask() {
    std::printf("[TEST] fdit_edit_feather_mask_f32...\n");
    const int W = 128, H = 128;
    const size_t N = static_cast<size_t>(W) * H;
    std::vector<float> h_in(N, 0.0f);
    for (int y = 56; y < 72; ++y)
        for (int x = 56; x < 72; ++x)
            h_in[y * W + x] = 1.0f;
    // Inject NaN / +/-Inf in corner
    h_in[0] = std::numeric_limits<float>::quiet_NaN();
    h_in[1] = std::numeric_limits<float>::infinity();
    h_in[2] = -std::numeric_limits<float>::infinity();

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_OK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    // Pure dilation by 5 px (no feather)
    int32_t rc = fdit_edit_feather_mask_f32(d_in, d_out, W, H, 5, 0.0f, nullptr);
    CHECK_COND(rc == 0, "dilate rc=%d", rc);
    std::vector<float> h_dil(N);
    CUDA_OK(cudaMemcpy(h_dil.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    int minx = W, miny = H, maxx = -1, maxy = -1;
    int nonfinite = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float v = h_dil[y * W + x];
            if (!std::isfinite(v) || v < 0.0f || v > 1.0f) ++nonfinite;
            if (v > 0.5f) {
                minx = std::min(minx, x);
                miny = std::min(miny, y);
                maxx = std::max(maxx, x);
                maxy = std::max(maxy, y);
            }
        }
    }
    CHECK_COND(nonfinite == 0, "dilate nonfinite/out-of-range=%d", nonfinite);
    CHECK_COND(minx == 51 && miny == 51 && maxx == 76 && maxy == 76,
               "dilate bbox (%d,%d..%d,%d) expected (51,51..76,76)", minx, miny, maxx, maxy);

    // In-place dilate + Gaussian feather
    rc = fdit_edit_feather_mask_f32(d_in, d_in, W, H, 4, 6.0f, nullptr);
    CHECK_COND(rc == 0, "inplace feather rc=%d", rc);
    std::vector<float> h_fth(N);
    CUDA_OK(cudaMemcpy(h_fth.data(), d_in, N * sizeof(float), cudaMemcpyDeviceToHost));
    nonfinite = 0;
    int mid_vals = 0;
    for (float v : h_fth) {
        if (!std::isfinite(v) || v < 0.0f || v > 1.0f) ++nonfinite;
        if (v > 0.05f && v < 0.95f) ++mid_vals;
    }
    CHECK_COND(nonfinite == 0, "feather nonfinite=%d", nonfinite);
    CHECK_COND(mid_vals > 100, "expected smooth transition pixels, got %d", mid_vals);
    CHECK_COND(h_fth[64 * W + 64] > 0.98f, "center expected ~1.0, got %.4f", h_fth[64 * W + 64]);
    CHECK_COND(h_fth[0] == 0.0f && h_fth[1] == 0.0f && h_fth[2] == 0.0f,
               "corner NaN/Inf not sanitized to 0: %.4f %.4f %.4f", h_fth[0], h_fth[1], h_fth[2]);

    cudaFree(d_in);
    cudaFree(d_out);
    std::printf("  [PASS] mask dilation + in-place Gaussian feather + NaN/Inf clamp\n");
}

/* ---- 3. Outpaint Prepare Tests (MIRROR_BLUR, SOLID #808080, EDGE_HOLD) ---- */
void test_outpaint_prepare() {
    std::printf("[TEST] fdit_edit_prepare_outpaint_f16...\n");
    const int SW = 128, SH = 96;
    const int PL = 0, PR = 48, PT = 32, PB = 0; // Right & top only! Left & bottom unpadded!
    const int DW = SW + PL + PR;
    const int DH = SH + PT + PB;

    std::vector<uint16_t> h_src(static_cast<size_t>(SW) * SH * 3);
    for (int y = 0; y < SH; ++y) {
        for (int x = 0; x < SW; ++x) {
            size_t idx = (static_cast<size_t>(y) * SW + x) * 3;
            h_src[idx + 0] = f32_to_f16_bits(0.1f + 0.8f * x / (SW - 1));
            h_src[idx + 1] = f32_to_f16_bits(0.2f + 0.6f * y / (SH - 1));
            h_src[idx + 2] = f32_to_f16_bits(0.75f - 0.5f * ((x + y) % 17) / 16.0f);
        }
    }

    uint16_t* d_src = nullptr;
    uint16_t* d_dst = nullptr;
    float* d_mask = nullptr;
    CUDA_OK(cudaMalloc(&d_src, h_src.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_dst, static_cast<size_t>(DW) * DH * 3 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_mask, static_cast<size_t>(DW) * DH * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    std::vector<uint16_t> h_dst(static_cast<size_t>(DW) * DH * 3);
    std::vector<float> h_mask(static_cast<size_t>(DW) * DH);

    const float gray = 128.0f / 255.0f;
    const uint16_t gray_u16 = f32_to_f16_bits(gray);
    const int modes[3] = {
        FDIT_OUTPAINT_PAD_MIRROR_BLUR,
        FDIT_OUTPAINT_PAD_SOLID,
        FDIT_OUTPAINT_PAD_EDGE_HOLD
    };

    for (int mode : modes) {
        CUDA_OK(cudaMemset(d_dst, 0x55, h_dst.size() * sizeof(uint16_t)));
        CUDA_OK(cudaMemset(d_mask, 0, h_mask.size() * sizeof(float)));
        int32_t rc = fdit_edit_prepare_outpaint_f16(
            d_src, SW, SH, PL, PR, PT, PB,
            mode, gray, gray, gray,
            24.0f, 12.0f, d_dst, d_mask, nullptr);
        CHECK_COND(rc == 0, "outpaint mode=%d rc=%d", mode, rc);
        CUDA_OK(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_mask.data(), d_mask, h_mask.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // 0-ULP interior check
        size_t interior_diffs = 0;
        for (int y = 0; y < SH; ++y) {
            for (int x = 0; x < SW; ++x) {
                size_t si = (static_cast<size_t>(y) * SW + x) * 3;
                size_t di = (static_cast<size_t>(y + PT) * DW + (x + PL)) * 3;
                if (h_dst[di + 0] != h_src[si + 0] ||
                    h_dst[di + 1] != h_src[si + 1] ||
                    h_dst[di + 2] != h_src[si + 2]) {
                    ++interior_diffs;
                }
            }
        }
        CHECK_COND(interior_diffs == 0, "mode=%d interior_diffs=%zu", mode, interior_diffs);

        // SOLID mode exact #808080 check in padded region
        if (mode == FDIT_OUTPAINT_PAD_SOLID) {
            size_t solid_diffs = 0;
            for (int y = 0; y < DH; ++y) {
                for (int x = 0; x < DW; ++x) {
                    bool in_src = (x >= PL && x < PL + SW && y >= PT && y < PT + SH);
                    if (!in_src) {
                        size_t di = (static_cast<size_t>(y) * DW + x) * 3;
                        if (h_dst[di] != gray_u16 || h_dst[di + 1] != gray_u16 || h_dst[di + 2] != gray_u16)
                            ++solid_diffs;
                    }
                }
            }
            CHECK_COND(solid_diffs == 0, "SOLID #808080 pad diffs=%zu", solid_diffs);
        }

        // All padded mask == 1.0f
        size_t pad_mask_bad = 0;
        for (int y = 0; y < DH; ++y) {
            for (int x = 0; x < DW; ++x) {
                bool in_src = (x >= PL && x < PL + SW && y >= PT && y < PT + SH);
                if (!in_src && h_mask[y * DW + x] != 1.0f) ++pad_mask_bad;
            }
        }
        CHECK_COND(pad_mask_bad == 0, "mode=%d pad_mask_bad=%zu", mode, pad_mask_bad);

        // Unpadded left edge (x=0, away from top feather) and bottom edge (y=DH-1, away from right feather) MUST be 0.0f
        CHECK_COND(h_mask[(PT + SH - 1) * DW + 0] == 0.0f,
                   "mode=%d unpadded bottom-left corner mask=%.6f", mode, h_mask[(PT + SH - 1) * DW + 0]);
        CHECK_COND(h_mask[(PT + 50) * DW + 0] == 0.0f,
                   "mode=%d unpadded left edge mask=%.6f", mode, h_mask[(PT + 50) * DW + 0]);
        CHECK_COND(h_mask[(PT + SH - 1) * DW + 40] == 0.0f,
                   "mode=%d unpadded bottom edge mask=%.6f", mode, h_mask[(PT + SH - 1) * DW + 40]);

        // Strictly monotonic non-decreasing across right feather ramp at y = PT + 60
        int ry = PT + 60;
        bool mono = true;
        int strict_inc = 0;
        for (int x = PL + SW - 26; x < PL + SW; ++x) {
            float a = h_mask[ry * DW + x];
            float b = h_mask[ry * DW + x + 1];
            if (b + 1e-7f < a) mono = false;
            if (b > a + 1e-5f) ++strict_inc;
        }
        CHECK_COND(mono && strict_inc >= 18,
                   "mode=%d right feather monotonicity failed (mono=%d strict_inc=%d)",
                   mode, static_cast<int>(mono), strict_inc);
    }

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_mask);
    std::printf("  [PASS] outpaint pad (MIRROR_BLUR, SOLID #808080, EDGE_HOLD): 0-ULP interior, unpadded=0, monotonic ramp\n");
}

/* ---- 4. Multi-Band Laplacian Blend + ROI Paste-Back Tests ---- */
void test_laplacian_and_roi_blend() {
    std::printf("[TEST] fdit_edit_laplacian_blend_f16 + paste_roi_blend_f16...\n");
    const int W = 512, H = 512;
    const size_t npx = static_cast<size_t>(W) * H;
    std::vector<uint16_t> h_base(npx * 3);
    std::vector<uint16_t> h_edit(npx * 3);
    std::vector<float> h_mask(npx, 0.0f);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float tex = 0.03f * std::sin(0.65f * x) * std::cos(0.55f * y);
            float b = 0.22f + tex;
            float e = 0.80f + tex; // +0.58 lighting step!
            size_t idx = (static_cast<size_t>(y) * W + x) * 3;
            h_base[idx + 0] = f32_to_f16_bits(b);
            h_base[idx + 1] = f32_to_f16_bits(b + 0.04f);
            h_base[idx + 2] = f32_to_f16_bits(b + 0.08f);
            h_edit[idx + 0] = f32_to_f16_bits(e);
            h_edit[idx + 1] = f32_to_f16_bits(e - 0.02f);
            h_edit[idx + 2] = f32_to_f16_bits(e - 0.05f);

            // Narrow 4px ramp at x=256 so naive alpha has a sharp visible lighting seam
            if (x >= 258) h_mask[y * W + x] = 1.0f;
            else if (x >= 254) h_mask[y * W + x] = (x - 254) / 4.0f;
            else h_mask[y * W + x] = 0.0f;
        }
    }

    uint16_t *d_base = nullptr, *d_edit = nullptr, *d_out = nullptr;
    float* d_mask = nullptr;
    CUDA_OK(cudaMalloc(&d_base, npx * 3 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_edit, npx * 3 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_out, npx * 3 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_mask, npx * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_base, h_base.data(), npx * 3 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_edit, h_edit.data(), npx * 3 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_mask, h_mask.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

    size_t scratch_bytes = fdit_edit_laplacian_scratch_bytes(W, H, 6);
    CHECK_COND(scratch_bytes > 0, "scratch_bytes == 0");
    void* d_scratch = nullptr;
    CUDA_OK(cudaMalloc(&d_scratch, scratch_bytes));

    // Identity check: edit == base
    int32_t rc = fdit_edit_laplacian_blend_f16(
        d_base, d_base, d_mask, d_out, W, H, 6, d_scratch, scratch_bytes, nullptr);
    CHECK_COND(rc == 0, "identity blend rc=%d", rc);
    std::vector<uint16_t> h_out(npx * 3);
    CUDA_OK(cudaMemcpy(h_out.data(), d_out, npx * 3 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    float id_max_err = 0.0f;
    size_t id_lock_diffs = 0;
    for (size_t i = 0; i < npx; ++i) {
        if (h_mask[i] <= 0.0f) {
            if (h_out[i * 3] != h_base[i * 3] || h_out[i * 3 + 1] != h_base[i * 3 + 1] ||
                h_out[i * 3 + 2] != h_base[i * 3 + 2])
                ++id_lock_diffs;
        }
        for (int c = 0; c < 3; ++c) {
            float err = std::fabs(f16_bits_to_f32(h_out[i * 3 + c]) - f16_bits_to_f32(h_base[i * 3 + c]));
            if (err > id_max_err) id_max_err = err;
        }
    }
    CHECK_COND(id_lock_diffs == 0 && id_max_err <= 2.5e-3f,
               "identity: lock_diffs=%zu max_err=%.6f", id_lock_diffs, id_max_err);

    // Lighting step seam check vs naive alpha blend
    rc = fdit_edit_laplacian_blend_f16(
        d_base, d_edit, d_mask, d_out, W, H, 6, d_scratch, scratch_bytes, nullptr);
    CHECK_COND(rc == 0, "step blend rc=%d", rc);
    CUDA_OK(cudaMemcpy(h_out.data(), d_out, npx * 3 * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    size_t lock_diffs = 0;
    for (size_t i = 0; i < npx; ++i) {
        if (h_mask[i] <= 0.0f) {
            if (h_out[i * 3] != h_base[i * 3] || h_out[i * 3 + 1] != h_base[i * 3 + 1] ||
                h_out[i * 3 + 2] != h_base[i * 3 + 2])
                ++lock_diffs;
        }
    }
    CHECK_COND(lock_diffs == 0, "step blend 0-ULP lock diffs=%zu", lock_diffs);

    // Compare max & RMS horizontal gradient across seam zone x in [250..264], y in [128..384]
    double lap_sq = 0.0, raw_sq = 0.0;
    double lap_max_g = 0.0, raw_max_g = 0.0;
    int gcnt = 0;
    for (int y = 128; y < 384; ++y) {
        for (int x = 250; x < 264; ++x) {
            // Note: inspect x >= 254 (inside seam transition right of hard 0-lock) AND include full window
            size_t i0 = static_cast<size_t>(y) * W + x;
            size_t i1 = i0 + 1;
            float l0 = f16_bits_to_f32(h_out[i0 * 3]);
            float l1 = f16_bits_to_f32(h_out[i1 * 3]);
            float m0 = h_mask[i0], m1 = h_mask[i1];
            float r0 = f16_bits_to_f32(h_base[i0 * 3]) * (1.0f - m0) + f16_bits_to_f32(h_edit[i0 * 3]) * m0;
            float r1 = f16_bits_to_f32(h_base[i1 * 3]) * (1.0f - m1) + f16_bits_to_f32(h_edit[i1 * 3]) * m1;
            double gl = std::fabs(static_cast<double>(l1 - l0));
            double gr = std::fabs(static_cast<double>(r1 - r0));
            lap_sq += gl * gl;
            raw_sq += gr * gr;
            if (gl > lap_max_g) lap_max_g = gl;
            if (gr > raw_max_g) raw_max_g = gr;
            ++gcnt;
        }
    }
    double lap_rms = std::sqrt(lap_sq / gcnt);
    double raw_rms = std::sqrt(raw_sq / gcnt);
    std::printf("    seam grad (narrow 4px mask, +0.58 step): raw_rms=%.4f lap_rms=%.4f (%.2fx drop), raw_max=%.4f lap_max=%.4f\n",
                raw_rms, lap_rms, raw_rms / std::max(lap_rms, 1e-9), raw_max_g, lap_max_g);
    CHECK_COND(lap_rms < raw_rms * 0.70, "expected lap_rms significantly below raw_rms");

    // NaN / +/-Inf injection safety + auto-alloc NULL scratch + in-place out==base
    std::vector<uint16_t> h_edit_nan = h_edit;
    std::vector<float> h_mask_nan = h_mask;
    h_edit_nan[(256 * W + 300) * 3 + 0] = 0x7E00; // FP16 NaN
    h_edit_nan[(256 * W + 301) * 3 + 1] = 0x7C00; // FP16 +Inf
    h_edit_nan[(256 * W + 302) * 3 + 2] = 0xFC00; // FP16 -Inf
    h_mask_nan[200 * W + 320] = std::numeric_limits<float>::quiet_NaN();
    h_mask_nan[200 * W + 321] = -std::numeric_limits<float>::infinity();
    h_mask_nan[200 * W + 322] = std::numeric_limits<float>::infinity();
    CUDA_OK(cudaMemcpy(d_edit, h_edit_nan.data(), npx * 3 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_mask, h_mask_nan.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_out, h_base.data(), npx * 3 * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
    rc = fdit_edit_laplacian_blend_f16(d_out, d_edit, d_mask, d_out, W, H, 0, nullptr, 0, nullptr);
    CHECK_COND(rc == 0, "NaN in-place blend rc=%d", rc);
    CUDA_OK(cudaMemcpy(h_out.data(), d_out, npx * 3 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    size_t nonfinite = 0;
    for (uint16_t b : h_out) {
        if (!std::isfinite(f16_bits_to_f32(b))) ++nonfinite;
    }
    CHECK_COND(nonfinite == 0, "NaN/Inf leaked into output: %zu", nonfinite);
    // NaN and -Inf mask pixels MUST lock 0-ULP to base!
    size_t p_nan = static_cast<size_t>(200) * W + 320;
    size_t p_ninf = static_cast<size_t>(200) * W + 321;
    CHECK_COND(h_out[p_nan * 3] == h_base[p_nan * 3] &&
               h_out[p_nan * 3 + 1] == h_base[p_nan * 3 + 1] &&
               h_out[p_nan * 3 + 2] == h_base[p_nan * 3 + 2],
               "NaN mask pixel did not lock bit-exact to base");
    CHECK_COND(h_out[p_ninf * 3] == h_base[p_ninf * 3], "-Inf mask pixel did not lock bit-exact to base");

    // Soft circular ROI crop + resize + paste_roi_blend_f16 roundtrip
    std::vector<float> h_cmask(npx, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = x - 180.0f, dy = y - 220.0f;
            float dist = std::sqrt(dx * dx + dy * dy);
            if (dist < 40.0f) h_cmask[y * W + x] = 1.0f;
            else if (dist < 64.0f) {
                float t = (dist - 40.0f) / 24.0f;
                h_cmask[y * W + x] = 0.5f * (1.0f + std::cos(3.14159265f * t));
            }
        }
    }
    FditEditRoi roi{};
    CHECK_COND(fdit_edit_plan_inpaint_roi(W, H, h_cmask.data(), 0.05f, 384, 0.35f, 16, &roi) == 0 &&
               roi.has_mask == 1, "circle ROI plan failed");
    uint16_t* d_work = nullptr;
    CUDA_OK(cudaMalloc(&d_work, static_cast<size_t>(roi.work_w) * roi.work_h * 3 * sizeof(uint16_t)));
    // Crop+resize edited patch
    CUDA_OK(cudaMemcpy(d_edit, h_edit.data(), npx * 3 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    rc = fdit_edit_crop_resize_f16(d_edit, W, H, 3,
                                   roi.crop_x, roi.crop_y, roi.crop_w, roi.crop_h,
                                   d_work, roi.work_w, roi.work_h, nullptr);
    CHECK_COND(rc == 0, "crop_resize rc=%d", rc);
    CUDA_OK(cudaMemcpy(d_mask, h_cmask.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
    rc = fdit_edit_paste_roi_blend_f16(d_base, d_work, d_mask, d_out, W, H, &roi, 5, nullptr);
    CHECK_COND(rc == 0, "paste_roi_blend rc=%d", rc);
    CUDA_OK(cudaMemcpy(h_out.data(), d_out, npx * 3 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    size_t outside_diffs = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            bool in_crop = (x >= roi.crop_x && x < roi.crop_x + roi.crop_w &&
                            y >= roi.crop_y && y < roi.crop_y + roi.crop_h);
            if (!in_crop || h_cmask[i] <= 0.0f) {
                if (h_out[i * 3] != h_base[i * 3] || h_out[i * 3 + 1] != h_base[i * 3 + 1] ||
                    h_out[i * 3 + 2] != h_base[i * 3 + 2])
                    ++outside_diffs;
            }
        }
    }
    float center_r = f16_bits_to_f32(h_out[(220 * W + 180) * 3 + 0]);
    CHECK_COND(outside_diffs == 0, "paste_roi outside/unmasked diffs=%zu", outside_diffs);
    CHECK_COND(center_r > 0.65f, "paste_roi center expected ~0.80, got %.4f", center_r);

    cudaFree(d_work);
    cudaFree(d_scratch);
    cudaFree(d_base);
    cudaFree(d_edit);
    cudaFree(d_out);
    cudaFree(d_mask);
    std::printf("  [PASS] Laplacian blend (identity=%.5f, 0-ULP lock, NaN-safe) + crop/resize + paste_roi\n",
                id_max_err);
}

/* ---- 5. Alpha Post-Processing Utilities Tests ---- */
void test_alpha_utils() {
    std::printf("[TEST] fdit_alpha_* post-processing utilities...\n");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    // 5a. ea_score_to_alpha exact values
    std::vector<float> h_scores = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, qnan, -pinf, pinf};
    std::vector<float> h_alpha(h_scores.size(), -1.0f);
    float* d_sc = nullptr;
    CUDA_OK(cudaMalloc(&d_sc, h_scores.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_sc, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    // In-place
    CHECK_COND(fdit_alpha_decoder_ea_score_to_alpha_f32(d_sc, d_sc, static_cast<int64_t>(h_scores.size()), nullptr) == 0,
               "ea_score_to_alpha failed");
    CUDA_OK(cudaMemcpy(h_alpha.data(), d_sc, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const float kPi = 3.14159265358979323846f;
    CHECK_COND(h_alpha[0] == 0.0f && h_alpha[1] == 0.0f, "ea(-2/-1)=%.6f/%.6f", h_alpha[0], h_alpha[1]);
    CHECK_COND(std::fabs(h_alpha[2] - std::pow(std::sin(kPi * 0.125f), 2.0f)) < 1e-5f, "ea(-0.5)=%.6f", h_alpha[2]);
    CHECK_COND(std::fabs(h_alpha[3] - 0.5f) < 1e-5f, "ea(0)=%.6f", h_alpha[3]);
    CHECK_COND(std::fabs(h_alpha[4] - std::pow(std::sin(kPi * 0.375f), 2.0f)) < 1e-5f, "ea(0.5)=%.6f", h_alpha[4]);
    CHECK_COND(std::fabs(h_alpha[5] - 1.0f) < 1e-5f && std::fabs(h_alpha[6] - 1.0f) < 1e-5f,
               "ea(1/2)=%.6f/%.6f", h_alpha[5], h_alpha[6]);
    CHECK_COND(h_alpha[7] == 0.0f && h_alpha[8] == 0.0f && std::fabs(h_alpha[9] - 1.0f) < 1e-5f,
               "ea(NaN/-Inf/+Inf)=%.6f/%.6f/%.6f", h_alpha[7], h_alpha[8], h_alpha[9]);
    cudaFree(d_sc);

    // 5b. Premultiply <-> Unpremultiply roundtrip + Defringe + Checkerboard + RGBA8/RGBA16 pack
    const int W = 64, H = 64;
    const size_t npx = static_cast<size_t>(W) * H;
    std::vector<uint16_t> h_rgb(npx * 3);
    std::vector<float> h_a(npx, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = x - 32.0f, dy = y - 32.0f;
            float r = std::sqrt(dx * dx + dy * dy);
            size_t i = static_cast<size_t>(y) * W + x;
            if (r <= 14.0f) {
                h_rgb[i * 3 + 0] = f32_to_f16_bits(0.90f);
                h_rgb[i * 3 + 1] = f32_to_f16_bits(0.15f);
                h_rgb[i * 3 + 2] = f32_to_f16_bits(0.10f);
                h_a[i] = 1.0f;
            } else if (r <= 20.0f) {
                // Dark halo on fringe! (RGB=0 while alpha in (0, 0.6))
                h_rgb[i * 3 + 0] = f32_to_f16_bits(0.0f);
                h_rgb[i * 3 + 1] = f32_to_f16_bits(0.0f);
                h_rgb[i * 3 + 2] = f32_to_f16_bits(0.0f);
                h_a[i] = 0.6f * (20.0f - r) / 6.0f;
            } else {
                h_rgb[i * 3 + 0] = f32_to_f16_bits(0.0f);
                h_rgb[i * 3 + 1] = f32_to_f16_bits(0.0f);
                h_rgb[i * 3 + 2] = f32_to_f16_bits(0.0f);
                h_a[i] = 0.0f;
            }
        }
    }

    uint16_t *d_rgb = nullptr, *d_pm = nullptr, *d_st = nullptr, *d_df = nullptr, *d_chk = nullptr;
    uint8_t* d_u8 = nullptr;
    uint16_t* d_u16 = nullptr;
    float* d_a = nullptr;
    CUDA_OK(cudaMalloc(&d_rgb, npx * 3 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_pm, npx * 4 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_st, npx * 4 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_df, npx * 4 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_chk, npx * 3 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_u8, npx * 4 * sizeof(uint8_t)));
    CUDA_OK(cudaMalloc(&d_u16, npx * 4 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_a, npx * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_rgb, h_rgb.data(), npx * 3 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_a, h_a.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

    // RGB+A -> premul RGBA -> straight RGBA
    CHECK_COND(fdit_alpha_premultiply_f16(d_rgb, d_a, d_pm, W, H, nullptr) == 0, "premul RGB+A failed");
    CHECK_COND(fdit_alpha_unpremultiply_f16(d_pm, d_st, W, H, 1e-4f, nullptr) == 0, "unpremul failed");
    std::vector<uint16_t> h_st(npx * 4);
    CUDA_OK(cudaMemcpy(h_st.data(), d_st, npx * 4 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    size_t cidx = (32 * W + 32) * 4;
    CHECK_COND(std::fabs(f16_bits_to_f32(h_st[cidx + 0]) - 0.90f) < 2e-3f &&
               std::fabs(f16_bits_to_f32(h_st[cidx + 3]) - 1.0f) < 1e-3f,
               "roundtrip center bad: (%.4f, %.4f)",
               f16_bits_to_f32(h_st[cidx]), f16_bits_to_f32(h_st[cidx + 3]));
    CHECK_COND(std::isfinite(f16_bits_to_f32(h_st[0])) && f16_bits_to_f32(h_st[0]) == 0.0f,
               "alpha=0 corner non-zero/non-finite");

    // Also test RGBA->premul (alpha_f32_opt == NULL)
    CHECK_COND(fdit_alpha_premultiply_f16(d_st, nullptr, d_pm, W, H, nullptr) == 0, "premul RGBA failed");

    // Defringe (propagate red foreground outward into black halo; solid & alpha stay 0-ULP!)
    CHECK_COND(fdit_alpha_defringe_f16(d_st, d_df, W, H, 0.95f, 8, nullptr) == 0, "defringe failed");
    std::vector<uint16_t> h_df(npx * 4);
    CUDA_OK(cudaMemcpy(h_df.data(), d_df, npx * 4 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    size_t solid_diffs = 0, alpha_diffs = 0;
    for (size_t i = 0; i < npx; ++i) {
        if (h_df[i * 4 + 3] != h_st[i * 4 + 3]) ++alpha_diffs;
        if (f16_bits_to_f32(h_st[i * 4 + 3]) >= 0.95f) {
            if (h_df[i * 4 + 0] != h_st[i * 4 + 0] ||
                h_df[i * 4 + 1] != h_st[i * 4 + 1] ||
                h_df[i * 4 + 2] != h_st[i * 4 + 2])
                ++solid_diffs;
        }
    }
    // Check halo pixel at (32+16, 32) -> dist=16, was RGB=(0,0,0), now should be clean red (~0.90, 0.15, 0.10)!
    size_t hidx = (32 * W + 48) * 4;
    float hr = f16_bits_to_f32(h_df[hidx + 0]);
    float hg = f16_bits_to_f32(h_df[hidx + 1]);
    float hb = f16_bits_to_f32(h_df[hidx + 2]);
    CHECK_COND(solid_diffs == 0 && alpha_diffs == 0,
               "defringe mutated solid=%zu or alpha=%zu", solid_diffs, alpha_diffs);
    CHECK_COND(hr > 0.85f && hg < 0.20f && hb < 0.15f,
               "defringe halo pixel expected red (0.90,0.15,0.10), got (%.4f,%.4f,%.4f)", hr, hg, hb);

    // In-place defringe matches out-of-place
    CHECK_COND(fdit_alpha_defringe_f16(d_st, d_st, W, H, 0.95f, 8, nullptr) == 0, "defringe inplace failed");
    std::vector<uint16_t> h_df_ip(npx * 4);
    CUDA_OK(cudaMemcpy(h_df_ip.data(), d_st, npx * 4 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_COND(h_df_ip == h_df, "defringe inplace != out-of-place");

    // Checkerboard preview
    CHECK_COND(fdit_alpha_checkerboard_f16(d_df, d_chk, W, H, 8, 0.2f, 0.8f, 0, nullptr) == 0, "checkerboard failed");
    std::vector<uint16_t> h_chk(npx * 3);
    CUDA_OK(cudaMemcpy(h_chk.data(), d_chk, npx * 3 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_COND(std::fabs(f16_bits_to_f32(h_chk[0]) - 0.2f) < 2e-3f &&
               std::fabs(f16_bits_to_f32(h_chk[8 * 3]) - 0.8f) < 2e-3f,
               "checkerboard tiles bad: %.4f / %.4f",
               f16_bits_to_f32(h_chk[0]), f16_bits_to_f32(h_chk[8 * 3]));
    CHECK_COND(std::fabs(f16_bits_to_f32(h_chk[(32 * W + 32) * 3]) - 0.90f) < 2e-3f,
               "checkerboard opaque center bad");

    // Pack RGBA8 (linear and sRGB) + RGBA16
    CHECK_COND(fdit_alpha_pack_rgba8_from_f16(d_df, d_u8, W, H, 0, 0, nullptr) == 0, "pack_rgba8 linear failed");
    std::vector<uint8_t> h_u8(npx * 4);
    CUDA_OK(cudaMemcpy(h_u8.data(), d_u8, npx * 4, cudaMemcpyDeviceToHost));
    CHECK_COND(std::abs(static_cast<int>(h_u8[cidx + 0]) - 230) <= 1 && h_u8[cidx + 3] == 255,
               "rgba8 linear center=(%u,%u)", h_u8[cidx], h_u8[cidx + 3]);

    CHECK_COND(fdit_alpha_pack_rgba8_from_f16(d_df, d_u8, W, H, 1, 0, nullptr) == 0, "pack_rgba8 srgb failed");
    CUDA_OK(cudaMemcpy(h_u8.data(), d_u8, npx * 4, cudaMemcpyDeviceToHost));
    CHECK_COND(h_u8[cidx + 0] >= 240 && h_u8[cidx + 3] == 255,
               "rgba8 srgb center=(%u,%u)", h_u8[cidx], h_u8[cidx + 3]);

    CHECK_COND(fdit_alpha_pack_rgba16_from_f16(d_df, d_u16, W, H, 0, nullptr) == 0, "pack_rgba16 failed");
    std::vector<uint16_t> h_u16(npx * 4);
    CUDA_OK(cudaMemcpy(h_u16.data(), d_u16, npx * 4 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_COND(h_u16[cidx + 0] > 58000 && h_u16[cidx + 0] < 60000 && h_u16[cidx + 3] == 65535,
               "rgba16 center=(%u,%u)", h_u16[cidx], h_u16[cidx + 3]);

    cudaFree(d_rgb);
    cudaFree(d_pm);
    cudaFree(d_st);
    cudaFree(d_df);
    cudaFree(d_chk);
    cudaFree(d_u8);
    cudaFree(d_u16);
    cudaFree(d_a);
    std::printf("  [PASS] alpha utils (ea_score, premul/unpremul, defringe 0-ULP, checkerboard, RGBA8/16)\n");
}

/* ---- 6. Real AlphaAnything Checkpoint Load + Truncated Reject + Smoke Run ---- */
void test_alpha_decoder_ckpt(const std::string& ckpt_path) {
    if (ckpt_path.empty()) {
        std::printf("[SKIP] --alpha-ckpt not passed; skipping real checkpoint load\n");
        return;
    }
    std::printf("[TEST] fdit_alpha_decoder (real ckpt: %s)...\n", ckpt_path.c_str());

    // Truncated file reject test (no SIGSEGV!)
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string trunc_path = (tmp_dir / "fdit_e1_trunc_test.safetensors").string();
    {
        std::ifstream ifs(ckpt_path, std::ios::binary);
        std::vector<char> buf(4096);
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        std::ofstream ofs(trunc_path, std::ios::binary);
        ofs.write(buf.data(), ifs.gcount());
    }
    fdit_alpha_decoder_t* bad_dec = nullptr;
    int32_t bad_rc = fdit_alpha_decoder_create(trunc_path.c_str(), 0.0f, 0, &bad_dec);
    std::remove(trunc_path.c_str());
    CHECK_COND(bad_rc < 0 && bad_dec == nullptr, "truncated safetensors should fail cleanly: rc=%d", bad_rc);

    // Non-existent path
    const std::string missing_path = (tmp_dir / "fdit_e1_does_not_exist_999.safetensors").string();
    bad_rc = fdit_alpha_decoder_create(missing_path.c_str(), 0.0f, 0, &bad_dec);
    CHECK_COND(bad_rc < 0 && bad_dec == nullptr, "missing file should fail cleanly: rc=%d", bad_rc);

    // Load real 47.45 MB WLuLi/AlphaAnything checkpoint
    fdit_alpha_decoder_t* dec = nullptr;
    int32_t rc = fdit_alpha_decoder_create(ckpt_path.c_str(), 64.0f, 8, &dec);
    CHECK_COND(rc == 0 && dec != nullptr, "alpha_decoder_create failed: rc=%d", rc);
    if (rc != 0 || !dec) return;

    FditAlphaDecoderInfo info{};
    CHECK_COND(fdit_alpha_decoder_get_info(dec, &info) == 0, "get_info failed");
    CHECK_COND(info.num_tensors_loaded == 163, "tensors_loaded=%d expected 163", info.num_tensors_loaded);
    CHECK_COND(info.stage_channels[0] == 256 && info.stage_channels[1] == 256 &&
               info.stage_channels[2] == 192 && info.stage_channels[3] == 128 &&
               info.stage_channels[4] == 96,
               "unexpected stage_channels: [%d,%d,%d,%d,%d]",
               info.stage_channels[0], info.stage_channels[1], info.stage_channels[2],
               info.stage_channels[3], info.stage_channels[4]);
    CHECK_COND(info.injection_rank == 64 && info.head_channels == 128 && info.attention_heads == 8,
               "unexpected hyperparams: rank=%d head=%d heads=%d",
               info.injection_rank, info.head_channels, info.attention_heads);

    // Deterministic forward smoke at base=16 (output 128x128)
    const int bh = 16, bw = 16;
    auto make_tap = [](int c, int h, int w, float seed) {
        size_t n = static_cast<size_t>(c) * h * w;
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = 0.1f * std::sin(seed + 0.013f * static_cast<float>(i % 997));
        return v;
    };
    auto t_in = make_tap(512, bh, bw, 0.1f);
    auto t_m0 = make_tap(512, bh, bw, 0.2f);
    auto t_m1 = make_tap(512, bh, bw, 0.3f);
    auto t_u0_0 = make_tap(512, bh, bw, 0.4f);
    auto t_u0_1 = make_tap(512, bh, bw, 0.5f);
    auto t_u0_2 = make_tap(512, bh, bw, 0.6f);
    auto t_u1_0 = make_tap(512, bh * 2, bw * 2, 0.7f);
    auto t_u1_1 = make_tap(512, bh * 2, bw * 2, 0.8f);
    auto t_u1_2 = make_tap(512, bh * 2, bw * 2, 0.9f);
    auto t_u2_0 = make_tap(256, bh * 4, bw * 4, 1.0f);
    auto t_u2_1 = make_tap(256, bh * 4, bw * 4, 1.1f);
    auto t_u2_2 = make_tap(256, bh * 4, bw * 4, 1.2f);
    auto t_u3_0 = make_tap(128, bh * 8, bw * 8, 1.3f);
    auto t_u3_1 = make_tap(128, bh * 8, bw * 8, 1.4f);
    auto t_u3_2 = make_tap(128, bh * 8, bw * 8, 1.5f);

    FditAlphaVaeTaps taps{};
    taps.rgb_conv_in = t_in.data();
    taps.rgb_mid[0] = t_m0.data(); taps.rgb_mid[1] = t_m1.data();
    taps.rgb_up0[0] = t_u0_0.data(); taps.rgb_up0[1] = t_u0_1.data(); taps.rgb_up0[2] = t_u0_2.data();
    taps.rgb_up1[0] = t_u1_0.data(); taps.rgb_up1[1] = t_u1_1.data(); taps.rgb_up1[2] = t_u1_2.data();
    taps.rgb_up2[0] = t_u2_0.data(); taps.rgb_up2[1] = t_u2_1.data(); taps.rgb_up2[2] = t_u2_2.data();
    taps.rgb_up3[0] = t_u3_0.data(); taps.rgb_up3[1] = t_u3_1.data(); taps.rgb_up3[2] = t_u3_2.data();
    taps.taps_are_device = 0;

    std::vector<float> out_a(static_cast<size_t>(bh * 8) * (bw * 8));
    std::vector<float> out_s(out_a.size());
    rc = fdit_alpha_decoder_run_from_taps_f32(dec, &taps, bh, bw, out_a.data(), out_s.data(), 0, nullptr);
    CHECK_COND(rc == 0, "alpha run failed: rc=%d", rc);
    int bad = 0;
    double mean_a = 0.0;
    for (size_t i = 0; i < out_a.size(); ++i) {
        if (!std::isfinite(out_a[i]) || out_a[i] < 0.0f || out_a[i] > 1.0f || !std::isfinite(out_s[i]))
            ++bad;
        mean_a += out_a[i];
    }
    mean_a /= out_a.size();
    CHECK_COND(bad == 0, "alpha output bad count=%d", bad);
    fdit_alpha_decoder_get_info(dec, &info);
    std::printf("  [PASS] real AlphaAnything ckpt: %d tensors, %.2f MiB VRAM, load=%.2f ms, 128x128 decode=%.2f ms, mean_a=%.4f, gates=[%.3f,%.3f,%.3f,%.3f,%.3f]\n",
                info.num_tensors_loaded, info.weights_vram_bytes / (1024.0 * 1024.0),
                info.load_ms, info.decode_ms, mean_a,
                info.stage_gates[0], info.stage_gates[1], info.stage_gates[2],
                info.stage_gates[3], info.stage_gates[4]);
    fdit_alpha_decoder_destroy(dec);
}

/* ---- 7. Performance Benchmarks (1K, 2K, 4K) ---- */
struct BenchCtx {
    int W, H;
    int src_w, src_h, pad;
    uint16_t *d_base, *d_edit, *d_out, *d_src, *d_rgba, *d_rgba_out;
    uint8_t *d_u8;
    float *d_mask, *d_mask_out;
    void *d_scratch;
    size_t scratch_bytes;
    cudaStream_t stream;
};

void run_benchmarks() {
    std::printf("[BENCH] Warm median GPU timings (1K / 2K / 4K):\n");
    const int sizes[3] = {1024, 2048, 4096};
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    for (int S : sizes) {
        BenchCtx c{};
        c.W = S; c.H = S;
        c.pad = S / 8;
        c.src_w = S - 2 * c.pad;
        c.src_h = S;
        c.stream = stream;
        size_t npx = static_cast<size_t>(S) * S;
        c.scratch_bytes = fdit_edit_laplacian_scratch_bytes(S, S, 0);

        CUDA_OK(cudaMalloc(&c.d_base, npx * 3 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&c.d_edit, npx * 3 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&c.d_out, npx * 3 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&c.d_src, static_cast<size_t>(c.src_w) * c.src_h * 3 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&c.d_rgba, npx * 4 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&c.d_rgba_out, npx * 4 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&c.d_u8, npx * 4));
        CUDA_OK(cudaMalloc(&c.d_mask, npx * sizeof(float)));
        CUDA_OK(cudaMalloc(&c.d_mask_out, npx * sizeof(float)));
        CUDA_OK(cudaMalloc(&c.d_scratch, c.scratch_bytes));
        CUDA_OK(cudaMemsetAsync(c.d_base, 0x38, npx * 3 * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(c.d_edit, 0x3C, npx * 3 * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(c.d_src, 0x38, static_cast<size_t>(c.src_w) * c.src_h * 3 * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(c.d_rgba, 0x38, npx * 4 * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(c.d_mask, 0, npx * sizeof(float), stream));

        int iters = (S <= 1024) ? 15 : (S <= 2048 ? 11 : 7);
        double ms_lap = measure_ms_median(3, iters, stream, [](void* p) {
            auto* b = static_cast<BenchCtx*>(p);
            fdit_edit_laplacian_blend_f16(b->d_base, b->d_edit, b->d_mask, b->d_out,
                                          b->W, b->H, 0, b->d_scratch, b->scratch_bytes, b->stream);
        }, &c);
        double ms_outp = measure_ms_median(3, iters, stream, [](void* p) {
            auto* b = static_cast<BenchCtx*>(p);
            fdit_edit_prepare_outpaint_f16(b->d_src, b->src_w, b->src_h, b->pad, b->pad, 0, 0,
                                           FDIT_OUTPAINT_PAD_MIRROR_BLUR, 0.5f, 0.5f, 0.5f,
                                           48.0f, 16.0f, b->d_out, b->d_mask_out, b->stream);
        }, &c);
        double ms_fth = measure_ms_median(3, iters, stream, [](void* p) {
            auto* b = static_cast<BenchCtx*>(p);
            fdit_edit_feather_mask_f32(b->d_mask, b->d_mask_out, b->W, b->H, 8, 12.0f, b->stream);
        }, &c);
        double ms_df = measure_ms_median(3, iters, stream, [](void* p) {
            auto* b = static_cast<BenchCtx*>(p);
            fdit_alpha_defringe_f16(b->d_rgba, b->d_rgba_out, b->W, b->H, 0.95f, 6, b->stream);
        }, &c);
        double ms_chk = measure_ms_median(3, iters, stream, [](void* p) {
            auto* b = static_cast<BenchCtx*>(p);
            fdit_alpha_checkerboard_f16(b->d_rgba, b->d_out, b->W, b->H, 16, 0.25f, 0.75f, 0, b->stream);
        }, &c);
        double ms_u8 = measure_ms_median(3, iters, stream, [](void* p) {
            auto* b = static_cast<BenchCtx*>(p);
            fdit_alpha_pack_rgba8_from_f16(b->d_rgba, b->d_u8, b->W, b->H, 1, 0, b->stream);
        }, &c);

        std::printf("  %dx%d: lap_blend=%.3f ms (scratch=%.1f MiB) | outpaint_prep=%.3f ms | feather=%.3f ms | defringe(6x)=%.3f ms | checker=%.3f ms | rgba8=%.3f ms\n",
                    S, S, ms_lap, c.scratch_bytes / (1024.0 * 1024.0),
                    ms_outp, ms_fth, ms_df, ms_chk, ms_u8);

        cudaFree(c.d_base);
        cudaFree(c.d_edit);
        cudaFree(c.d_out);
        cudaFree(c.d_src);
        cudaFree(c.d_rgba);
        cudaFree(c.d_rgba_out);
        cudaFree(c.d_u8);
        cudaFree(c.d_mask);
        cudaFree(c.d_mask_out);
        cudaFree(c.d_scratch);
    }
    cudaStreamDestroy(stream);
}

/* ---- 8. 3-Cycle [0, 0, 0] B VRAM Leak Gate ---- */
void test_vram_leak_3cycles(const std::string& ckpt_path) {
    std::printf("[TEST] 3-cycle VRAM leak gate...\n");
    const int W = 512, H = 512;
    const size_t npx = static_cast<size_t>(W) * H;

    // Tiny tap pool for alpha_decoder create/run/destroy leak check
    const int bh = 8, bw = 8;
    std::vector<float> z512_1(512 * bh * bw, 0.05f);
    std::vector<float> z512_2(512 * (bh * 2) * (bw * 2), 0.05f);
    std::vector<float> z256_4(256 * (bh * 4) * (bw * 4), 0.05f);
    std::vector<float> z128_8(128 * (bh * 8) * (bw * 8), 0.05f);
    std::vector<float> out_a((bh * 8) * (bw * 8));
    FditAlphaVaeTaps taps{};
    taps.rgb_conv_in = z512_1.data();
    taps.rgb_mid[0] = z512_1.data(); taps.rgb_mid[1] = z512_1.data();
    taps.rgb_up0[0] = z512_1.data(); taps.rgb_up0[1] = z512_1.data(); taps.rgb_up0[2] = z512_1.data();
    taps.rgb_up1[0] = z512_2.data(); taps.rgb_up1[1] = z512_2.data(); taps.rgb_up1[2] = z512_2.data();
    taps.rgb_up2[0] = z256_4.data(); taps.rgb_up2[1] = z256_4.data(); taps.rgb_up2[2] = z256_4.data();
    taps.rgb_up3[0] = z128_8.data(); taps.rgb_up3[1] = z128_8.data(); taps.rgb_up3[2] = z128_8.data();
    taps.taps_are_device = 0;

    auto run_one_cycle = [&]() {
        uint16_t *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_rgba = nullptr;
        float *d_m = nullptr, *d_m2 = nullptr;
        cudaMalloc(&d_a, npx * 3 * sizeof(uint16_t));
        cudaMalloc(&d_b, npx * 3 * sizeof(uint16_t));
        cudaMalloc(&d_c, (W + 64) * H * 3 * sizeof(uint16_t));
        cudaMalloc(&d_rgba, npx * 4 * sizeof(uint16_t));
        cudaMalloc(&d_m, (W + 64) * H * sizeof(float));
        cudaMalloc(&d_m2, npx * sizeof(float));
        cudaMemset(d_a, 0x38, npx * 3 * sizeof(uint16_t));
        cudaMemset(d_b, 0x3C, npx * 3 * sizeof(uint16_t));
        cudaMemset(d_rgba, 0x38, npx * 4 * sizeof(uint16_t));
        cudaMemset(d_m, 0, (W + 64) * H * sizeof(float));

        fdit_edit_feather_mask_f32(d_m, d_m2, W, H, 6, 8.0f, nullptr);
        fdit_edit_prepare_outpaint_f16(d_a, W, H, 32, 32, 0, 0,
                                       FDIT_OUTPAINT_PAD_MIRROR_BLUR, 0.5f, 0.5f, 0.5f,
                                       16.0f, 8.0f, d_c, d_m, nullptr);
        // NULL scratch auto-alloc path!
        fdit_edit_laplacian_blend_f16(d_a, d_b, d_m2, d_a, W, H, 5, nullptr, 0, nullptr);
        FditEditRoi roi{};
        roi.has_mask = 1;
        roi.crop_x = 64; roi.crop_y = 64; roi.crop_w = 256; roi.crop_h = 256;
        roi.work_w = 256; roi.work_h = 256;
        fdit_edit_paste_roi_blend_f16(d_a, d_b, d_m2, d_a, W, H, &roi, 5, nullptr);
        fdit_alpha_defringe_f16(d_rgba, d_rgba, W, H, 0.9f, 4, nullptr);

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        cudaFree(d_rgba);
        cudaFree(d_m);
        cudaFree(d_m2);

        if (!ckpt_path.empty()) {
            fdit_alpha_decoder_t* dec = nullptr;
            if (fdit_alpha_decoder_create(ckpt_path.c_str(), 64.0f, 8, &dec) == 0 && dec) {
                fdit_alpha_decoder_run_from_taps_f32(dec, &taps, bh, bw, out_a.data(), nullptr, 0, nullptr);
                fdit_alpha_decoder_destroy(dec);
            }
        }
        cudaDeviceSynchronize();
    };

    // Warmup cycle to initialize CUDA/cuBLASLt driver context state
    run_one_cycle();
    size_t base_free = query_free_vram();
    int64_t deltas[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        run_one_cycle();
        size_t after_free = query_free_vram();
        deltas[i] = static_cast<int64_t>(base_free) - static_cast<int64_t>(after_free);
        base_free = after_free;
    }
    std::printf("  VRAM leak deltas (bytes): [%lld, %lld, %lld]\n",
                static_cast<long long>(deltas[0]),
                static_cast<long long>(deltas[1]),
                static_cast<long long>(deltas[2]));
    CHECK_COND(deltas[0] == 0 && deltas[1] == 0 && deltas[2] == 0,
               "VRAM leak detected: [%lld, %lld, %lld] B",
               static_cast<long long>(deltas[0]),
               static_cast<long long>(deltas[1]),
               static_cast<long long>(deltas[2]));
}

} // namespace

int main(int argc, char** argv) {
    std::string ckpt_path;
    bool skip_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--alpha-ckpt") == 0 && i + 1 < argc) {
            ckpt_path = argv[++i];
        } else if (std::strcmp(argv[i], "--no-bench") == 0) {
            skip_bench = true;
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 2;
    }
    std::printf("Ferrite-DiT Phase E1 Test Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_roi_planner();
    test_feather_mask();
    test_outpaint_prepare();
    test_laplacian_and_roi_blend();
    test_alpha_utils();
    test_alpha_decoder_ckpt(ckpt_path);
    if (!skip_bench) run_benchmarks();
    test_vram_leak_3cycles(ckpt_path);

    if (g_failures == 0) {
        std::printf("\nALL PHASE E1 TESTS PASSED (0 failures)!\n");
        return 0;
    }
    std::fprintf(stderr, "\nPHASE E1 TESTS FAILED: %d failure(s)\n", g_failures);
    return 1;
}
