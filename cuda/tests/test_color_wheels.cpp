/*
 * test_color_wheels.cpp -- Wave FD-W19e (ferrite-dit)
 *
 * Standalone GPU test for fdit_color_wheels_apply_rgb_f32.
 * Test hygiene rules honored here:
 *   - every host->device transfer uses cudaMalloc + cudaMemcpyHostToDevice with
 *     byte counts multiplied by sizeof(T); host vectors are NEVER passed raw;
 *   - device output buffers are poisoned before CUDA Graph capture & replay;
 *   - cudaMemGetInfo delta == 0 is asserted across 3 repeated cycles AFTER one
 *     warm-up cycle;
 *   - NaN checks use std::isnan / std::isinf (never `x != NAN`); bit patterns
 *     are compared via uint32_t memcpy helpers.
 */

#include "fdit_color_wheels.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

static int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::printf("FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

#define CUDA_OK(call)                                                              \
    do {                                                                           \
        const cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                                \
            std::printf("FAIL [%s:%d]: %s -> %s\n", __FILE__, __LINE__,            \
                        #call, cudaGetErrorString(err__));                         \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

static_assert(sizeof(FditColorWheelsConfig) == 96, "config must be 96 bytes");
static_assert(alignof(FditColorWheelsConfig) == 4, "config must be 4-byte aligned");

static uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }

/* ------------------------------------------------------------------ */
/* FP64 CPU reference: exact mirror of the kernel math                 */
/* ------------------------------------------------------------------ */
/* Mirrors the device sanitize: non-finite -> 0, finite clamped into [0,1]. */
static double cw_sanitize_d(double v) {
    if (!std::isfinite(v)) return 0.0;
    if (v < 0.0) return 0.0;
    return v > 1.0 ? 1.0 : v;
}

static double cw_lin_to_srgb_d(double c) {
    if (!(c > 0.0)) return 0.0;
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

static double cw_srgb_to_linear_d(double c) {
    if (!(c > 0.0)) return 0.0;
    if (c <= 0.04045) return c / 12.92;
    double t = (c + 0.055) / 1.055;
    return std::pow(t, 2.4);
}

static double cw_nonneg_d(double v) { return (!std::isfinite(v) || v < 0.0) ? 0.0 : v; }

static void cw_rgb_to_oklab_d(double r, double g, double b, double& L, double& A, double& B) {
    double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    double l_ = std::cbrt(l), m_ = std::cbrt(m), s_ = std::cbrt(s);
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
}

static void cw_oklab_to_rgb_d(double L, double A, double B, double& r, double& g, double& b) {
    double l_ = L + 0.3963377774 * A + 0.2158037573 * B;
    double m_ = L - 0.1055613458 * A - 0.0638541728 * B;
    double s_ = L - 0.0894841775 * A - 1.2914855480 * B;
    double l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416365 * l - 3.3077115913 * m + 0.2309699548 * s;
    g = -1.2684379733 * l + 2.6097573493 * m - 0.3413193760 * s;
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

/* Graded-path reference for one pixel with effective wheel weight w_eff in [0,1]. */
static void cw_ref_graded(const float* src_px, double w_eff, const FditColorWheelsConfig& cfg, float out[3]) {
    double sr = cw_sanitize_d(src_px[0]);
    double sg = cw_sanitize_d(src_px[1]);
    double sb = cw_sanitize_d(src_px[2]);

    double r, g, b;
    if (cfg.input_is_linear) { r = sr; g = sg; b = sb; }
    else { r = cw_srgb_to_linear_d(sr); g = cw_srgb_to_linear_d(sg); b = cw_srgb_to_linear_d(sb); }

    /* ASC-CDL */
    r = std::pow(std::fmax(cfg.slope[0] * r + cfg.offset[0], 0.0), cfg.power[0]);
    g = std::pow(std::fmax(cfg.slope[1] * g + cfg.offset[1], 0.0), cfg.power[1]);
    b = std::pow(std::fmax(cfg.slope[2] * b + cfg.offset[2], 0.0), cfg.power[2]);

    /* Saturation around Rec.709 linear luma */
    double Y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    r = Y + cfg.saturation * (r - Y);
    g = Y + cfg.saturation * (g - Y);
    b = Y + cfg.saturation * (b - Y);

    /* Pivot contrast */
    r = cw_nonneg_d(cfg.pivot + (cw_nonneg_d(r) - cfg.pivot) * cfg.contrast);
    g = cw_nonneg_d(cfg.pivot + (cw_nonneg_d(g) - cfg.pivot) * cfg.contrast);
    b = cw_nonneg_d(cfg.pivot + (cw_nonneg_d(b) - cfg.pivot) * cfg.contrast);

    /* OKLab split-toning */
    double L, A, B;
    cw_rgb_to_oklab_d(r, g, b, L, A, B);
    const double pb = cfg.split_balance;
    auto clampz = [](double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); };
    const double w_hi = clampz((L - pb) / (1.0 - pb));
    const double w_sh = clampz((pb - L) / pb);
    const double denom = pb < 0.5 ? pb : (1.0 - pb);
    const double w_mid = clampz(1.0 - std::fabs(L - pb) / denom);
    A += w_sh * cfg.shadow_tint_a + w_mid * cfg.mid_tint_a + w_hi * cfg.high_tint_a;
    B += w_sh * cfg.shadow_tint_b + w_mid * cfg.mid_tint_b + w_hi * cfg.high_tint_b;
    /* Fixed-L gamut-safe chroma taper: mirrors the device 18-iteration
     * bisection on the tinted (A,B) pair with the [1e-4, 0.9999] margin. */
    {
        auto in_gamut = [&](double A_, double B_, double& rr, double& gg, double& bb) {
            cw_oklab_to_rgb_d(L, A_, B_, rr, gg, bb);
            return rr >= 1e-4 && rr <= 0.9999 && gg >= 1e-4 && gg <= 0.9999 &&
                   bb >= 1e-4 && bb <= 0.9999;
        };
        double rr, gg, bb;
        if (!in_gamut(A, B, rr, gg, bb)) {
            double lo_s = 0.0, hi_s = 1.0, s_ok = 0.0;
            for (int it = 0; it < 18; ++it) {
                const double mid = 0.5 * (lo_s + hi_s);
                if (in_gamut(A * mid, B * mid, rr, gg, bb)) { lo_s = mid; s_ok = mid; }
                else hi_s = mid;
            }
            A *= s_ok;
            B *= s_ok;
        }
        cw_oklab_to_rgb_d(L, A, B, r, g, b);
    }

    /* Wheel-weight blend against working-domain source */
    const double s_wr = cfg.input_is_linear ? sr : cw_srgb_to_linear_d(sr);
    const double s_wg = cfg.input_is_linear ? sg : cw_srgb_to_linear_d(sg);
    const double s_wb = cfg.input_is_linear ? sb : cw_srgb_to_linear_d(sb);
    r = s_wr + w_eff * (cw_nonneg_d(r) - s_wr);
    g = s_wg + w_eff * (cw_nonneg_d(g) - s_wg);
    b = s_wb + w_eff * (cw_nonneg_d(b) - s_wb);

    if (!cfg.input_is_linear) { r = cw_lin_to_srgb_d(r); g = cw_lin_to_srgb_d(g); b = cw_lin_to_srgb_d(b); }

    out[0] = std::isfinite(r) ? (float)r : src_px[0];
    out[1] = std::isfinite(g) ? (float)g : src_px[1];
    out[2] = std::isfinite(b) ? (float)b : src_px[2];
}

static void fill_lcg(float* buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)(s >> 8)) * (1.0f / 16777216.0f); /* [0,1) */
    }
}

static FditColorWheelsConfig make_strong_cfg(int invert_flag) {
    FditColorWheelsConfig cfg;
    fdit_color_wheels_default_config(&cfg);
    cfg.slope[0] = 0.85f; cfg.slope[1] = 1.15f; cfg.slope[2] = 1.45f;
    cfg.offset[0] = -0.05f; cfg.offset[1] = 0.02f; cfg.offset[2] = 0.08f;
    cfg.power[0] = 1.25f; cfg.power[1] = 0.9f; cfg.power[2] = 1.6f;
    cfg.saturation = 1.45f;
    cfg.contrast = 1.35f;
    cfg.shadow_tint_a = -0.08f; cfg.shadow_tint_b = 0.05f;
    cfg.mid_tint_a = 0.03f;     cfg.mid_tint_b = -0.04f;
    cfg.high_tint_a = 0.10f;    cfg.high_tint_b = 0.07f;
    cfg.split_balance = invert_flag ? 0.62f : 0.41f;
    cfg.opacity = 0.85f;
    cfg.invert_mask = invert_flag;
    return cfg;
}

static void test_default_config() {
    FditColorWheelsConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_color_wheels_default_config(&cfg);
    CHECK_TRUE(cfg.slope[0] == 1.0f && cfg.slope[1] == 1.0f && cfg.slope[2] == 1.0f, "default slope");
    CHECK_TRUE(cfg.offset[0] == 0.0f && cfg.offset[1] == 0.0f && cfg.offset[2] == 0.0f, "default offset");
    CHECK_TRUE(cfg.power[0] == 1.0f && cfg.power[1] == 1.0f && cfg.power[2] == 1.0f, "default power");
    CHECK_TRUE(cfg.saturation == 1.0f && cfg.contrast == 1.0f && cfg.opacity == 1.0f, "default scalars");
    CHECK_TRUE(cfg.pivot == 0.435f && cfg.split_balance == 0.50f && cfg.protect_thresh == 0.999f, "default pivots");
    CHECK_TRUE(cfg.shadow_tint_a == 0.0f && cfg.high_tint_b == 0.0f, "default tints zero");
    CHECK_TRUE(cfg.invert_mask == 0 && cfg.input_is_linear == 0 && cfg.reserved == 0, "default flags");
    fdit_color_wheels_default_config(nullptr); /* NULL-safe no-op must not crash */
    std::printf("PASS default_config\n");
}

static void test_error_codes() {
    const int W = 8, H = 8;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    float *src = nullptr, *dst = nullptr, *mask = nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&mask, plane_n * sizeof(float)));

    std::vector<float> h_src(img_n), h_plane(plane_n);
    fill_lcg(h_src.data(), img_n, 7u);
    fill_lcg(h_plane.data(), plane_n, 13u);
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(mask, h_plane.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    FditColorWheelsConfig cfg;
    fdit_color_wheels_default_config(&cfg);

    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(nullptr, nullptr, nullptr, dst, W, H, &cfg, 0) == -1, "null src -> -1");
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, nullptr, W, H, &cfg, 0) == -1, "null dst -> -1");
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, nullptr, 0) == -1, "null cfg -> -1");

    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, 0, H, &cfg, 0) == -2, "zero width -> -2");
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, -1, &cfg, 0) == -2, "negative height -> -2");

    FditColorWheelsConfig bad = cfg; bad.reserved = 1;
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &bad, 0) == -2, "reserved!=0 -> -2");
    bad = cfg; bad.slope[0] = 4.5f;
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &bad, 0) == -2, "slope OOR -> -2");
    bad = cfg; bad.saturation = NAN;
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &bad, 0) == -2, "NaN saturation -> -2");
    bad = cfg; bad.invert_mask = 2;
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &bad, 0) == -2, "invert_mask=2 -> -2");

    /* Misaligned device pointer -> rejected (-2). */
    float* mis = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(src) + 1);
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(mis, nullptr, nullptr, dst, W, H, &cfg, 0) == -2, "misaligned -> -2");
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, nullptr, mask, W, H, &cfg, 0) == -2, "dst==mask -> -2");
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, mask, mask, W, H, &cfg, 0) == -2, "dst==protect -> -2");
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, src + 3, W, H, &cfg, 0) == -2, "partial overlap -> -2");
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, nullptr, src, W, H, &cfg, 0) == 0, "in-place ok");

    CUDA_OK(cudaFree(src));
    CUDA_OK(cudaFree(dst));
    CUDA_OK(cudaFree(mask));
    std::printf("PASS error_codes\n");
}

static void test_parity_and_ulp() {
    const int W = 64, H = 48;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 42u);
    fill_lcg(h_mask.data(), plane_n, 99u);
    fill_lcg(h_prot.data(), plane_n, 123u);
    /* Inject non-finite / negative samples to exercise sanitization paths. */
    h_src[3] = NAN; h_src[7] = INFINITY; h_src[10] = -2.0f;

    float *src = nullptr, *dst = nullptr, *mask = nullptr, *prot = nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&mask, plane_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&prot, plane_n * sizeof(float)));
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    FditColorWheelsConfig def_cfg; fdit_color_wheels_default_config(&def_cfg);
    FditColorWheelsConfig strong = make_strong_cfg(0);
    FditColorWheelsConfig lin_inv = make_strong_cfg(1);
    lin_inv.input_is_linear = 1;

    const FditColorWheelsConfig* cfgs[3] = { &def_cfg, &strong, &lin_inv };

    for (int c = 0; c < 3; ++c) {
        const FditColorWheelsConfig& cfg = *cfgs[c];
        CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &cfg, 0) == 0, "parity launch ok");
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<float> h_dst(img_n);
        CUDA_OK(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));

        double worst = 0.0;
        int violations = 0;
        for (size_t p = 0; p < plane_n; ++p) {
            const float* spx = h_src.data() + p * 3;
            float* dpx = h_dst.data() + p * 3;

            const bool ph = std::isfinite(h_prot[p]) && h_prot[p] >= cfg.protect_thresh;
            const float m_raw = h_mask[p];
            const double m = std::isfinite(m_raw) ? (double)m_raw : 0.0; /* non-finite mask -> zero weight */
            double m_eff = cfg.invert_mask ? (1.0 - m) : m;
            if (m_eff < 0.0) m_eff = 0.0;
            if (m_eff > 1.0) m_eff = 1.0;

            if (ph || m_eff <= 0.0) {
                /* Strict 0-ULP: bitwise identity with the raw source bits. */
                for (int k = 0; k < 3; ++k) {
                    if (f32_bits(spx[k]) != f32_bits(dpx[k])) ++violations;
                }
            } else {
                float exp_px[3];
                cw_ref_graded(spx, m_eff * (double)cfg.opacity, cfg, exp_px);
                for (int k = 0; k < 3; ++k) {
                    if (!std::isfinite(dpx[k])) { ++violations; continue; }
                    const double diff = std::fabs((double)dpx[k] - (double)exp_px[k]);
                    if (diff > worst) worst = diff;
                    if (diff > 8e-3) ++violations; /* FP32-vs-FP64 parity tolerance */
                }
            }
        }
        CHECK_TRUE(violations == 0, "parity/ULP violations (config variant)");
        std::printf("PASS parity cfg%d worst_abs_diff=%.3e\n", c, worst);
    }

    /* Explicit NaN-bit preservation under protect / zero-weight / invert /
     * opacity==0 semantics (strong has invert_mask=0). */
    {
        h_prot[5] = 1.0f;                 /* protected pixel -> bitwise copy   */
        h_src[9 * 3 + 0] = NAN;           /* NaN sample inside protected pixel */
        h_prot[9] = 1.0f;
        h_mask[20] = NAN;                 /* non-finite mask -> weight 0 -> passthrough */
        CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &strong, 0) == 0, "ulp launch ok");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> h_dst(img_n);
        CUDA_OK(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int k = 0; k < 3; ++k) {
            CHECK_TRUE(f32_bits(h_src[5 * 3 + k]) == f32_bits(h_dst[5 * 3 + k]), "protected pixel bitwise");
            CHECK_TRUE(f32_bits(h_src[9 * 3 + k]) == f32_bits(h_dst[9 * 3 + k]), "protected NaN bits preserved");
            CHECK_TRUE(f32_bits(h_src[20 * 3 + k]) == f32_bits(h_dst[20 * 3 + k]), "NaN mask -> zero weight passthrough bitwise");
        }

        /* invert_mask=1: mask=1 -> m_eff=0 -> bitwise passthrough. */
        const FditColorWheelsConfig inv = make_strong_cfg(1);
        h_mask[20] = 1.0f;
        CUDA_OK(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &inv, 0) == 0, "invert launch ok");
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int k = 0; k < 3; ++k) {
            CHECK_TRUE(f32_bits(h_src[20 * 3 + k]) == f32_bits(h_dst[20 * 3 + k]), "invert mask=1 passthrough bitwise");
        }

        /* opacity==0 -> full bitwise passthrough everywhere. */
        FditColorWheelsConfig op0 = strong; op0.opacity = 0.0f;
        CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &op0, 0) == 0, "opacity0 launch ok");
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        int op0_mismatch = 0;
        for (size_t i = 0; i < img_n; ++i) {
            if (f32_bits(h_src[i]) != f32_bits(h_dst[i])) ++op0_mismatch;
        }
        CHECK_TRUE(op0_mismatch == 0, "opacity==0 bitwise passthrough everywhere");
    }

    /* Extreme finite inputs (1e38f / -1e38f / inf / NaN) clamp into [0,1]:
     * every graded output stays finite and matches the FP64 reference. */
    {
        std::vector<float> h_ext(img_n);
        fill_lcg(h_ext.data(), img_n, 77u);
        h_ext[1 * 3 + 0] = 1e38f;
        h_ext[4 * 3 + 1] = -1e38f;
        h_ext[61 * 3 + 2] = INFINITY;
        h_ext[62 * 3 + 0] = NAN;
        CUDA_OK(cudaMemcpy(src, h_ext.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &def_cfg, 0) == 0, "extreme launch ok");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> h_dst(img_n);
        CUDA_OK(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (size_t p = 0; p < plane_n; ++p) {
            const float* spx = h_ext.data() + p * 3;
            float* dpx = h_dst.data() + p * 3;
            float exp_px[3];
            cw_ref_graded(spx, (double)def_cfg.opacity, def_cfg, exp_px);
            for (int k = 0; k < 3; ++k) {
                if (!std::isfinite(dpx[k])) { ++bad; continue; }
                if (std::fabs((double)dpx[k] - (double)exp_px[k]) > 8e-3) ++bad;
            }
        }
        CHECK_TRUE(bad == 0, "extreme-input parity (clamped to [0,1], all finite)");
    }

    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst)); CUDA_OK(cudaFree(mask)); CUDA_OK(cudaFree(prot));
    std::printf("PASS parity_and_ulp\n");
}

static void test_graph() {
    const int W = 32, H = 24;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 5u);
    fill_lcg(h_mask.data(), plane_n, 6u);
    fill_lcg(h_prot.data(), plane_n, 7u);

    float *src=nullptr,*dst_a=nullptr,*dst_b=nullptr,*mask=nullptr,*prot=nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst_a, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst_b, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&mask, plane_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&prot, plane_n * sizeof(float)));
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    FditColorWheelsConfig cfg = make_strong_cfg(0);

    /* Direct-launch reference bits. */
    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_a, W, H, &cfg, 0) == 0, "direct launch");
    CUDA_OK(cudaDeviceSynchronize());

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));

    /* Poison dst_b BEFORE capture. */
    CUDA_OK(cudaMemsetAsync(dst_b, 0xCD, img_n * sizeof(float), stream));
    CUDA_OK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc = fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_b, W, H, &cfg, stream);
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    CHECK_TRUE(rc == 0, "captured apply rc==0");
    CHECK_TRUE(graph != nullptr, "graph created");
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<float> h_a(img_n), h_r1(img_n), h_r2(img_n);
    CUDA_OK(cudaMemcpy(h_a.data(), dst_a, img_n * sizeof(float), cudaMemcpyDeviceToHost));

    /* Replay #1 after poisoning. */
    CUDA_OK(cudaMemsetAsync(dst_b, 0xCD, img_n * sizeof(float), stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaMemcpy(h_r1.data(), dst_b, img_n * sizeof(float), cudaMemcpyDeviceToHost));

    /* Replay #2 after re-poisoning: must be bitwise identical (determinism). */
    CUDA_OK(cudaMemsetAsync(dst_b, 0xCD, img_n * sizeof(float), stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaMemcpy(h_r2.data(), dst_b, img_n * sizeof(float), cudaMemcpyDeviceToHost));

    int mismatches = 0;
    for (size_t i = 0; i < img_n; ++i) {
        if (f32_bits(h_a[i]) != f32_bits(h_r1[i])) ++mismatches;
        if (f32_bits(h_r1[i]) != f32_bits(h_r2[i])) ++mismatches;
        if (!std::isfinite(h_r1[i])) ++mismatches; /* LCG source is finite -> all outputs finite */
    }
    CHECK_TRUE(mismatches == 0, "graph replay bitwise determinism + parity with direct launch");

    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst_a)); CUDA_OK(cudaFree(dst_b));
    CUDA_OK(cudaFree(mask)); CUDA_OK(cudaFree(prot));
    std::printf("PASS graph\n");
}

static void test_zero_leak() {
    const int W = 64, H = 64;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;

    float *src=nullptr,*dst=nullptr,*mask=nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&mask, plane_n * sizeof(float)));

    std::vector<float> h_src(img_n), h_mask(plane_n);
    fill_lcg(h_src.data(), img_n, 11u);
    fill_lcg(h_mask.data(), plane_n, 12u);
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    FditColorWheelsConfig cfg = make_strong_cfg(0);

    /* Warm-up cycle first (lazy context settling). */
    for (int i = 0; i < 10; ++i) {
        CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, nullptr, dst, W, H, &cfg, 0) == 0, "leak warmup launch");
    }
    CUDA_OK(cudaDeviceSynchronize());

    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_before = 0, total = 0;
        CUDA_OK(cudaMemGetInfo(&free_before, &total));
        for (int i = 0; i < 25; ++i) {
            CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, mask, nullptr, dst, W, H, &cfg, 0) == 0, "leak cycle launch");
        }
        CUDA_OK(cudaDeviceSynchronize());
        size_t free_after = 0;
        CUDA_OK(cudaMemGetInfo(&free_after, &total));
        CHECK_TRUE(free_after == free_before, "zero-leak: memGetInfo delta == 0");
        std::printf("PASS zero_leak cycle %d delta=%lld\n", cycle,
                    (long long)((long long)free_after - (long long)free_before));
    }

    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst)); CUDA_OK(cudaFree(mask));
    std::printf("PASS zero_leak\n");
}

static void test_perf_26mp() {
    const int W = 6784, H = 3840; /* ~26 MP */
    const size_t img_n = (size_t)W * H * 3;

    std::vector<float> h_src(img_n);
    fill_lcg(h_src.data(), img_n, 2024u);

    float *src=nullptr,*dst=nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst, img_n * sizeof(float)));
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));

    FditColorWheelsConfig cfg = make_strong_cfg(0);

    CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &cfg, 0) == 0, "perf warmup");
    CUDA_OK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_OK(cudaEventCreate(&t0));
    CUDA_OK(cudaEventCreate(&t1));

    float times_ms[5];
    for (int i = 0; i < 5; ++i) {
        CUDA_OK(cudaEventRecord(t0, 0));
        CHECK_TRUE(fdit_color_wheels_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &cfg, 0) == 0, "perf launch");
        CUDA_OK(cudaEventRecord(t1, 0));
        CUDA_OK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, t0, t1));
        times_ms[i] = ms;
    }

    for (int i = 1; i < 5; ++i) { /* insertion sort -> median */
        float key = times_ms[i]; int j = i - 1;
        while (j >= 0 && times_ms[j] > key) { times_ms[j + 1] = times_ms[j]; --j; }
        times_ms[j + 1] = key;
    }
    const float median_ms = times_ms[2];
    std::printf("INFO perf_26mp median=%.3f ms (%.3f %.3f %.3f %.3f %.3f)\n",
                median_ms, times_ms[0], times_ms[1], times_ms[2], times_ms[3], times_ms[4]);
    CHECK_TRUE(median_ms < 4.0f, "26MP grade under 4 ms");

    std::vector<float> h_dst(img_n);
    CUDA_OK(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
    size_t nonfinite = 0;
    for (size_t i = 0; i < img_n; ++i) {
        if (std::isnan(h_dst[i]) || std::isinf(h_dst[i])) ++nonfinite;
    }
    CHECK_TRUE(nonfinite == 0, "perf output all finite");

    CUDA_OK(cudaEventDestroy(t0)); CUDA_OK(cudaEventDestroy(t1));
    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst));
    std::printf("PASS perf_26mp\n");
}

int main() {
    test_default_config();
    test_error_codes();
    test_parity_and_ulp();
    test_graph();
    test_zero_leak();
    test_perf_26mp();

    if (g_failures == 0) {
        std::printf("ALL TESTS PASSED\n");
        return 0;
    }
    std::printf("%d FAILURE(S)\n", g_failures);
    return 1;
}

