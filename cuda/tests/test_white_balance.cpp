/*
 * test_white_balance.cpp -- Wave FD-W23d (ferrite-dit)
 *
 * Standalone GPU test for fdit_white_balance_apply_f32 / _compute_matrix.
 * Test hygiene rules honored here:
 *   - every host->device transfer uses cudaMalloc + cudaMemcpyHostToDevice with
 *     byte counts multiplied by sizeof(T); host vectors are NEVER passed raw;
 *   - device output buffers are poisoned before CUDA Graph capture & replay;
 *   - cudaMemGetInfo delta == 0 is asserted across 3 repeated cycles AFTER one
 *     warm-up cycle;
 *   - NaN checks use std::isnan / std::isinf (never `x != NAN`); bit patterns
 *     are compared via uint32_t memcpy helpers.
 */

#include "fdit_white_balance.h"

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

static_assert(sizeof(FditWhiteBalanceConfig) == 40, "config must be 40 bytes");
static_assert(alignof(FditWhiteBalanceConfig) == 4, "config must be 4-byte aligned");

static uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }
static float bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }

/* ------------------------------------------------------------------ */
/* FP64 CPU reference: exact mirror of the kernel math                 */
/* ------------------------------------------------------------------ */

/* Mirrors the device sanitize: non-finite -> 0, finite clamped into [0,1]. */
static double wb_sanitize_d(double v) {
    if (!std::isfinite(v)) return 0.0;
    if (v < 0.0) return 0.0;
    return v > 1.0 ? 1.0 : v;
}

static double wb_srgb_to_linear_d(double c) {
    if (!(c > 0.0)) return 0.0;
    if (c <= 0.04045) return c * (1.0 / 12.92);
    double t = (c + 0.055) * (1.0 / 1.055);
    return std::pow(t, 2.4);
}

static double wb_linear_to_srgb_d(double c) {
    if (!(c > 0.0)) return 0.0;
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

/* Exact step-by-step mirror of fdit_wb_kernel for one pixel. The matrix is the
 * SAME nine floats the kernel receives (public fdit_white_balance_compute_matrix).
 * Weight/passthrough decisions run in FLOAT exactly like the device so branch
 * outcomes can never diverge; graded math runs in FP64 and is checked against
 * the device within the parity tolerance (< 2e-5). */
static void wb_ref_pixel(const float* spx, bool has_mask, float mv_raw,
                         bool has_protect, float pv_raw,
                         const FditWhiteBalanceConfig& cfg, const float m[9],
                         double out[3], bool& passthrough) {
    passthrough = false;

    /* --- weight (float-exact mirror of device arithmetic) ----------- */
    float w = cfg.opacity;
    if (has_mask) {
        float mv = mv_raw;
        if (!std::isfinite(mv)) mv = 0.0f;      /* non-finite mask -> zero weight */
        if (cfg.invert_mask != 0) mv = 1.0f - mv;
        if (mv < 0.0f) mv = 0.0f;
        if (mv > 1.0f) mv = 1.0f;
        w *= mv;
    }

    const bool prot_hit = has_protect && std::isfinite(pv_raw) && (pv_raw >= 1.0f);
    if (prot_hit || w <= 0.0f) { passthrough = true; return; }

    double r = wb_sanitize_d(spx[0]);
    double g = wb_sanitize_d(spx[1]);
    double b = wb_sanitize_d(spx[2]);

    if (cfg.is_linear == 0) { r = wb_srgb_to_linear_d(r); g = wb_srgb_to_linear_d(g); b = wb_srgb_to_linear_d(b); }

    double ar = (double)m[0] * r + (double)m[1] * g + (double)m[2] * b;
    double ag = (double)m[3] * r + (double)m[4] * g + (double)m[5] * b;
    double ab = (double)m[6] * r + (double)m[7] * g + (double)m[8] * b;

    const double ys = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const double ya = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
    double fac = ys / std::fmax(ya, 1e-6);   /* continuous at the epsilon floor */
    fac = std::fmin(fac, 16.0);              /* bounded gain */
    const double f = cfg.preserve_luma * fac + (1.0 - cfg.preserve_luma);
    ar *= f; ag *= f; ab *= f;

    ar = ar < 0.0 ? 0.0 : ar; ag = ag < 0.0 ? 0.0 : ag; ab = ab < 0.0 ? 0.0 : ab;
    ar = ar > 1e4 ? 1e4 : ar; ag = ag > 1e4 ? 1e4 : ag; ab = ab > 1e4 ? 1e4 : ab;

    const double y = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
    double t = (y - 0.7) / 0.3;
    t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    t = t * t * (3.0 - 2.0 * t);             /* smoothstep roll-off */
    const double s = cfg.highlight_desat * t;
    ar += (y - ar) * s; ag += (y - ag) * s; ab += (y - ab) * s;

    const double wd = w;                      /* blend weight as double */
    ar = r * (1.0 - wd) + ar * wd;
    ag = g * (1.0 - wd) + ag * wd;
    ab = b * (1.0 - wd) + ab * wd;

    if (cfg.is_linear == 0) { ar = wb_linear_to_srgb_d(ar); ag = wb_linear_to_srgb_d(ag); ab = wb_linear_to_srgb_d(ab); }

    out[0] = ar; out[1] = ag; out[2] = ab;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

static void fill_lcg(float* buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)(s >> 8)) * (1.0f / 16777216.0f); /* [0,1) */
    }
}

/* Wild buffer: LCG values interleaved with extreme bit patterns built ONLY via
 * uint32 memcpy helpers (NaN payloads, +-Inf, huge finite, negatives, -0.0). */
static void fill_wild(float* buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        switch (i % 8u) {
            case 0: buf[i] = ((float)(s >> 8)) * (1.0f / 16777216.0f); break;          /* [0,1)      */
            case 1: buf[i] = bits_f32(0x7fc01234u + (s & 0x3fu)); break;               /* NaN        */
            case 2: buf[i] = bits_f32(0x7f800000u); break;                             /* +Inf       */
            case 3: buf[i] = bits_f32(0xff800000u); break;                             /* -Inf       */
            case 4: buf[i] = 3.0e38f; break;                                           /* huge fin.  */
            case 5: buf[i] = -0.5f; break;                                             /* negative   */
            case 6: buf[i] = bits_f32(0x80000000u); break;                             /* -0.0       */
            default: buf[i] = ((float)(s >> 9)) * (2.5f / 8388608.0f) - 0.75f; break;  /* [-.75,1.75)*/
        }
    }
}

static FditWhiteBalanceConfig make_wb_cfg(float src_k, float dst_k, float duv,
                                          int is_linear, int invert_flag) {
    FditWhiteBalanceConfig cfg;
    fdit_white_balance_default_config(&cfg);
    cfg.src_kelvin = src_k;
    cfg.dst_kelvin = dst_k;
    cfg.tint_duv = duv;
    cfg.preserve_luma = 1.0f;
    cfg.highlight_desat = 0.5f;
    cfg.opacity = 1.0f;
    cfg.is_linear = is_linear;
    cfg.invert_mask = invert_flag;
    return cfg;
}

/* ------------------------------------------------------------------ */
/* Tests                                                               */
/* ------------------------------------------------------------------ */

static void test_default_config() {
    FditWhiteBalanceConfig cfg;
    std::memset(&cfg, 0xA5, sizeof(cfg));
    fdit_white_balance_default_config(&cfg);
    CHECK_TRUE(cfg.src_kelvin == 6504.0f, "default src_kelvin == 6504");
    CHECK_TRUE(cfg.dst_kelvin == 6504.0f, "default dst_kelvin == 6504");
    CHECK_TRUE(cfg.tint_duv == 0.0f, "default tint_duv == 0");
    CHECK_TRUE(cfg.preserve_luma == 1.0f, "default preserve_luma == 1");
    CHECK_TRUE(cfg.highlight_desat == 0.2f, "default highlight_desat == 0.2");
    CHECK_TRUE(cfg.opacity == 1.0f, "default opacity == 1");
    CHECK_TRUE(cfg.is_linear == 0, "default is_linear == 0");
    CHECK_TRUE(cfg.invert_mask == 0, "default invert_mask == 0");
    CHECK_TRUE(cfg.reserved[0] == 0 && cfg.reserved[1] == 0, "default reserved == {0,0}");

    /* NULL-safe no-op must not crash. */
    fdit_white_balance_default_config(nullptr);

    /* compute_matrix NULL guards -> -1. */
    float m9[9];
    CHECK_TRUE(fdit_white_balance_compute_matrix(nullptr, m9) == -1, "compute_matrix NULL cfg -> -1");
    CHECK_TRUE(fdit_white_balance_compute_matrix(&cfg, nullptr) == -1, "compute_matrix NULL out -> -1");

    /* Default config => exact matrix identity (src == dst && duv == 0). */
    CHECK_TRUE(fdit_white_balance_compute_matrix(&cfg, m9) == 0, "compute_matrix default rc==0");
    double max_dev = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double dev = std::fabs((double)m9[i * 3 + j] - (i == j ? 1.0 : 0.0));
            if (dev > max_dev) max_dev = dev;
        }
    }
    std::printf("INFO identity matrix max deviation = %.3e\n", max_dev);
    CHECK_TRUE(max_dev < 1e-6, "identity matrix when src==dst && duv==0");

    /* Kelvin/duv range endpoints are valid and finite. */
    FditWhiteBalanceConfig c2;
    fdit_white_balance_default_config(&c2);
    c2.src_kelvin = 2000.0f; c2.dst_kelvin = 25000.0f; c2.tint_duv = 0.05f;
    CHECK_TRUE(fdit_white_balance_compute_matrix(&c2, m9) == 0, "endpoint kelvin/duv valid");
    bool finite_ok = true;
    for (int k = 0; k < 9; ++k) if (!std::isfinite(m9[k])) finite_ok = false;
    CHECK_TRUE(finite_ok, "endpoint matrix all finite");

    /* Duv != 0 must actually move the matrix off identity and stay finite. */
    fdit_white_balance_default_config(&c2); c2.tint_duv = -0.05f;
    CHECK_TRUE(fdit_white_balance_compute_matrix(&c2, m9) == 0, "duv-only matrix rc==0");
    double duv_dev = 0.0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        double d = std::fabs((double)m9[i * 3 + j] - (i == j ? 1.0 : 0.0)); if (d > duv_dev) duv_dev = d;
    }
    CHECK_TRUE(duv_dev > 1e-4, "duv shift changes the matrix");
    finite_ok = true; for (int k = 0; k < 9; ++k) if (!std::isfinite(m9[k])) finite_ok = false;
    CHECK_TRUE(finite_ok, "duv matrix all finite");

    /* Invalid configs rejected by compute_matrix too. */
    FditWhiteBalanceConfig bad;
    fdit_white_balance_default_config(&bad); bad.src_kelvin = 1999.0f;
    CHECK_TRUE(fdit_white_balance_compute_matrix(&bad, m9) == -2, "kelvin<2000 -> -2");
    fdit_white_balance_default_config(&bad); bad.reserved[1] = 7;
    CHECK_TRUE(fdit_white_balance_compute_matrix(&bad, m9) == -2, "reserved!=0 -> -2");

    std::printf("PASS default_config\n");
}

static void test_error_codes() {
    const int W = 8, H = 8;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;

    float *src=nullptr,*dst=nullptr,*mask=nullptr,*prot=nullptr,*big=nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&mask, plane_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&prot, plane_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&big, (img_n + plane_n) * sizeof(float)));

    std::vector<float> h_src(img_n);
    fill_lcg(h_src.data(), img_n, 3u);
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));

    FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.0f, 1, 0);

    /* NULL required pointers -> -1 (optional masks may be NULL: checked below). */
    CHECK_TRUE(fdit_white_balance_apply_f32(nullptr, dst, nullptr, nullptr, W, H, &cfg, 0) == -1, "NULL src -> -1");
    CHECK_TRUE(fdit_white_balance_apply_f32(src, nullptr, nullptr, nullptr, W, H, &cfg, 0) == -1, "NULL dst -> -1");
    CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, nullptr, 0) == -1, "NULL cfg -> -1");

    /* Bad dims -> -2. */
    CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, 0, H, &cfg, 0) == -2, "width=0 -> -2");
    CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, -5, &cfg, 0) == -2, "height<0 -> -2");
    CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, 1 << 30, 1 << 30, &cfg, 0) == -2, "dims overflow -> -2");

    /* Config range violations -> -2. */
    FditWhiteBalanceConfig t;
#define WB_EXPECT_BAD(field_expr, what) \
    do { fdit_white_balance_default_config(&t); field_expr; \
         CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &t, 0) == -2, what); } while (0)
    WB_EXPECT_BAD(t.src_kelvin = 1999.0f;, "src_kelvin<2000 -> -2");
    WB_EXPECT_BAD(t.dst_kelvin = 25001.0f;, "dst_kelvin>25000 -> -2");
    WB_EXPECT_BAD(t.tint_duv = 0.06f;, "duv out of range -> -2");
    WB_EXPECT_BAD(t.preserve_luma = -0.1f;, "preserve_luma<0 -> -2");
    WB_EXPECT_BAD(t.highlight_desat = 1.5f;, "highlight_desat>1 -> -2");
    WB_EXPECT_BAD(t.opacity = bits_f32(0x7fc00000u);, "NaN opacity -> -2");
    WB_EXPECT_BAD(t.is_linear = 2;, "is_linear=2 -> -2");
    WB_EXPECT_BAD(t.invert_mask = 5;, "invert_mask=5 -> -2");
    WB_EXPECT_BAD(t.reserved[0] = 9;, "reserved!=0 -> -2");
#undef WB_EXPECT_BAD

    /* Misaligned device pointer -> -2. */
    float* mis = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(src) + 1);
    CHECK_TRUE(fdit_white_balance_apply_f32(mis, dst, nullptr, nullptr, W, H, &cfg, 0) == -2, "misaligned -> -2");

    /* Partial src/dst overlap rejected: dst shifted one triple INSIDE src's buffer. */
    float* d_shift = big + 3;
    CHECK_TRUE(fdit_white_balance_apply_f32(big, d_shift, nullptr, nullptr, W, H, &cfg, 0) == -2,
               "partial src/dst overlap -> -2");

    /* dst must never alias mask/protect inputs (non-NULL only). */
    float* mask_inside = big + (img_n - plane_n);
    CHECK_TRUE(fdit_white_balance_apply_f32(big, big, mask_inside, nullptr, W, H, &cfg, 0) == -2,
               "dst overlaps mask -> -2");
    float* prot_inside = big + (img_n - plane_n);
    CHECK_TRUE(fdit_white_balance_apply_f32(big, big, nullptr, prot_inside, W, H, &cfg, 0) == -2,
               "dst overlaps protect -> -2");

    /* NULL optional masks are accepted (identity config -> fast-path copy). */
    FditWhiteBalanceConfig ident;
    fdit_white_balance_default_config(&ident);
    CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &ident, 0) == 0,
               "NULL optional masks accepted -> 0");
    CUDA_OK(cudaDeviceSynchronize());

    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst)); CUDA_OK(cudaFree(mask));
    CUDA_OK(cudaFree(prot)); CUDA_OK(cudaFree(big));
    std::printf("PASS error_codes\n");
}

static void test_parity_ulp() {
    const int W = 64, H = 48;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_wild(h_src.data(), img_n, 42u);   /* NaNs / Infs / 3e38f / negatives */
    fill_wild(h_mask.data(), plane_n, 43u);
    fill_wild(h_prot.data(), plane_n, 44u);

    float *src=nullptr,*dst=nullptr,*mask=nullptr,*prot=nullptr,*ip=nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&mask, plane_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&prot, plane_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&ip, img_n * sizeof(float)));
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(mask, h_mask.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(prot, h_prot.data(), plane_n * sizeof(float), cudaMemcpyHostToDevice));

    /* --- FP64 parity for BOTH is_linear domains ---------------------- */
    for (int lin = 0; lin <= 1; ++lin) {
        FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.02f, lin, 0);
        float m9[9];
        CHECK_TRUE(fdit_white_balance_compute_matrix(&cfg, m9) == 0, "parity matrix rc==0");
        CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, mask, prot, W, H, &cfg, 0) == 0,
                   "parity launch rc==0");
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<float> h_dst(img_n);
        CUDA_OK(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));

        int bad = 0;
        for (size_t p = 0; p < plane_n; ++p) {
            double exp_px[3]; bool pt = false;
            wb_ref_pixel(h_src.data() + p * 3, true, h_mask[p], true, h_prot[p], cfg, m9,
                         exp_px, pt);
            if (pt) {
                /* Passthrough must be bitwise-exact (NaN payloads included). */
                for (int k = 0; k < 3; ++k) {
                    if (f32_bits(h_dst[p * 3 + k]) != f32_bits(h_src[p * 3 + k])) ++bad;
                }
                continue;
            }
            for (int k = 0; k < 3; ++k) {
                const float got = h_dst[p * 3 + k];
                if (!std::isfinite(got)) { ++bad; continue; }
                if (std::fabs((double)got - exp_px[k]) > 2e-5) ++bad;
            }
        }
        std::printf("INFO parity lin=%d mismatches=%d\n", lin, bad);
        CHECK_TRUE(bad == 0, "FP64 parity < 2e-5 incl. wild-mask/protect passthrough bits");
    }

    /* --- In-place (dst==src) vs out-of-place bitwise parity ----------- */
    {
        FditWhiteBalanceConfig cfg = make_wb_cfg(9000.0f, 6504.0f, -0.01f, 0, 1);
        CUDA_OK(cudaMemcpy(ip, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &cfg, 0) == 0,
                   "oop launch rc==0");
        CHECK_TRUE(fdit_white_balance_apply_f32(ip, ip, nullptr, nullptr, W, H, &cfg, 0) == 0,
                   "in-place launch rc==0");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> h_oop(img_n), h_ip(img_n);
        CUDA_OK(cudaMemcpy(h_oop.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_ip.data(), ip, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i)
            if (f32_bits(h_oop[i]) != f32_bits(h_ip[i])) ++mism;
        CHECK_TRUE(mism == 0, "in-place dst==src bitwise parity vs out-of-place");
    }

    /* --- Exact 0-ULP identity / opacity==0 ---------------------------- */
    {
        /* Default config: src_kelvin == dst_kelvin && tint_duv == 0. */
        FditWhiteBalanceConfig ident;
        fdit_white_balance_default_config(&ident);
        CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &ident, 0) == 0,
                   "identity launch rc==0");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> h_id(img_n);
        CUDA_OK(cudaMemcpy(h_id.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i)
            if (f32_bits(h_id[i]) != f32_bits(h_src[i])) ++mism;
        CHECK_TRUE(mism == 0, "identity config is exact 0-ULP bit copy (NaN payloads preserved)");

        /* opacity == 0 with a NON-identity white point pair. */
        FditWhiteBalanceConfig op0 = make_wb_cfg(3200.0f, 6504.0f, 0.0f, 1, 0);
        op0.opacity = 0.0f;
        CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &op0, 0) == 0,
                   "opacity=0 launch rc==0");
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_id.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        mism = 0;
        for (size_t i = 0; i < img_n; ++i)
            if (f32_bits(h_id[i]) != f32_bits(h_src[i])) ++mism;
        CHECK_TRUE(mism == 0, "opacity=0 is exact 0-ULP bit copy");

        /* In-place identity must leave the buffer untouched (dst!=src guard).
         * Re-upload pristine source bits first: `ip` was mutated by the earlier
         * in-place grading launch above. */
        CUDA_OK(cudaMemcpy(ip, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_TRUE(fdit_white_balance_apply_f32(ip, ip, nullptr, nullptr, W, H, &ident, 0) == 0,
                   "in-place identity rc==0");
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_id.data(), ip, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        mism = 0;
        for (size_t i = 0; i < img_n; ++i)
            if (f32_bits(h_id[i]) != f32_bits(h_src[i])) ++mism;
        CHECK_TRUE(mism == 0, "in-place identity leaves bytes untouched");
    }

    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst)); CUDA_OK(cudaFree(mask));
    CUDA_OK(cudaFree(prot)); CUDA_OK(cudaFree(ip));
    std::printf("PASS parity_and_ulp\n");
}

static void test_directionality() {
    const int W = 4, H = 4;
    const size_t img_n = (size_t)W * H * 3;

    /* Neutral grey patch in the LINEAR domain: no transfer functions involved,
     * so channel ordering directly reveals the adaptation direction. */
    std::vector<float> h_src(img_n, 0.5f);
    float *src=nullptr,*dst=nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst, img_n * sizeof(float)));
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));

    auto apply_grey = [&](FditWhiteBalanceConfig cfg, float out[3]) -> bool {
        CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &cfg, 0) == 0,
                   "directionality launch rc==0");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> h_dst(img_n);
        CUDA_OK(cudaMemcpy(h_dst.data(), dst, img_n * sizeof(float), cudaMemcpyDeviceToHost));
        out[0] = h_dst[0]; out[1] = h_dst[1]; out[2] = h_dst[2];
        return true;
    };

    FditWhiteBalanceConfig base;
    fdit_white_balance_default_config(&base);
    base.is_linear = 1;
    base.preserve_luma = 0.0f;   /* isolate pure chromatic adaptation */
    base.highlight_desat = 0.0f;
    base.opacity = 1.0f;

    /* Warm tungsten (3200K) -> D65 must COOL the image: blue up, red down. */
    FditWhiteBalanceConfig cool = base;
    cool.src_kelvin = 3200.0f; cool.dst_kelvin = 6504.0f;
    float oc[3];
    apply_grey(cool, oc);
    std::printf("INFO grey 3200->6504: r=%.4f g=%.4f b=%.4f\n", oc[0], oc[1], oc[2]);
    CHECK_TRUE(oc[2] > oc[1] && oc[1] > oc[0], "3200K->6504K cools: b > g > r on grey");
    CHECK_TRUE(oc[2] > oc[0] + 0.05f, "3200K->6504K blue gain clearly positive");

    /* Blue-ish light (9000K) -> D65 must WARM the image: red up, blue down. */
    FditWhiteBalanceConfig warm = base;
    warm.src_kelvin = 9000.0f; warm.dst_kelvin = 6504.0f;
    float ow[3];
    apply_grey(warm, ow);
    std::printf("INFO grey 9000->6504: r=%.4f g=%.4f b=%.4f\n", ow[0], ow[1], ow[2]);
    CHECK_TRUE(ow[0] > ow[1] && ow[1] > ow[2], "9000K->6504K warms: r > g > b on grey");
    CHECK_TRUE(ow[0] > ow[2] + 0.05f, "9000K->6504K red gain clearly positive");

    /* Identity config leaves neutral grey untouched (within tolerance). */
    FditWhiteBalanceConfig ident = base;
    ident.src_kelvin = 6504.0f; ident.dst_kelvin = 6504.0f; ident.tint_duv = 0.0f;
    float oi[3];
    apply_grey(ident, oi);
    const double d0 = std::fabs(oi[0] - 0.5);
    const double d1 = std::fabs(oi[1] - 0.5);
    const double d2 = std::fabs(oi[2] - 0.5);
    const double dev = std::fmax(d0, std::fmax(d1, d2));
    CHECK_TRUE(dev < 1e-4, "identity config preserves neutral grey");

    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst));
    std::printf("PASS directionality\n");
}

static void test_graph() {
    const int W = 32, H = 24;
    const size_t img_n = (size_t)W * H * 3;

    std::vector<float> h_src(img_n);
    fill_lcg(h_src.data(), img_n, 5u);

    float *src=nullptr,*dst_a=nullptr,*dst_b=nullptr,*dst_c=nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst_a, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst_b, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst_c, img_n * sizeof(float)));
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));

    FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.0f, 1, 0);

    /* Direct-launch reference bits. */
    CHECK_TRUE(fdit_white_balance_apply_f32(src, dst_a, nullptr, nullptr, W, H, &cfg, 0) == 0,
               "direct launch rc==0");
    CUDA_OK(cudaDeviceSynchronize());

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));

    /* Poison dst_b BEFORE capture. */
    CUDA_OK(cudaMemsetAsync(dst_b, 0xCD, img_n * sizeof(float), stream));
    CUDA_OK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc = fdit_white_balance_apply_f32(src, dst_b, nullptr, nullptr, W, H, &cfg, stream);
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

    /* Replay #2 after re-poisoning: bitwise identical (determinism). */
    CUDA_OK(cudaMemsetAsync(dst_b, 0xCD, img_n * sizeof(float), stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaMemcpy(h_r2.data(), dst_b, img_n * sizeof(float), cudaMemcpyDeviceToHost));

    int mismatches = 0;
    for (size_t i = 0; i < img_n; ++i) {
        if (f32_bits(h_a[i]) != f32_bits(h_r1[i])) ++mismatches;
        if (f32_bits(h_r1[i]) != f32_bits(h_r2[i])) ++mismatches;
        if (!std::isfinite(h_r1[i])) ++mismatches; /* LCG source is finite -> outputs finite */
    }
    CHECK_TRUE(mismatches == 0, "graph replay bitwise determinism + parity with direct launch");

    /* The identity fast path (single capturable D2D memcpy node) must also be
     * graph-capture safe and produce an exact bit copy. */
    FditWhiteBalanceConfig ident;
    fdit_white_balance_default_config(&ident);
    cudaGraph_t g2 = nullptr; cudaGraphExec_t e2 = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc2 = fdit_white_balance_apply_f32(src, dst_c, nullptr, nullptr, W, H, &ident, stream);
    CUDA_OK(cudaStreamEndCapture(stream, &g2));
    CHECK_TRUE(rc2 == 0 && g2 != nullptr, "identity fast path captures into graph");
    CUDA_OK(cudaGraphInstantiate(&e2, g2, nullptr, nullptr, 0));
    CUDA_OK(cudaMemsetAsync(dst_c, 0xCD, img_n * sizeof(float), stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaGraphLaunch(e2, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<float> h_c(img_n);
    CUDA_OK(cudaMemcpy(h_c.data(), dst_c, img_n * sizeof(float), cudaMemcpyDeviceToHost));
    mismatches = 0;
    for (size_t i = 0; i < img_n; ++i)
        if (f32_bits(h_c[i]) != f32_bits(h_src[i])) ++mismatches;
    CHECK_TRUE(mismatches == 0, "graph-replayed identity copy is exact 0-ULP");

    CUDA_OK(cudaGraphExecDestroy(e2)); CUDA_OK(cudaGraphDestroy(g2));
    CUDA_OK(cudaGraphExecDestroy(exec)); CUDA_OK(cudaGraphDestroy(graph));
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst_a)); CUDA_OK(cudaFree(dst_b)); CUDA_OK(cudaFree(dst_c));
    std::printf("PASS graph\n");
}

static void test_zero_leak() {
    const int W = 64, H = 64;
    const size_t img_n = (size_t)W * H * 3;

    float *src=nullptr,*dst=nullptr;
    CUDA_OK(cudaMalloc(&src, img_n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dst, img_n * sizeof(float)));

    std::vector<float> h_src(img_n);
    fill_lcg(h_src.data(), img_n, 11u);
    CUDA_OK(cudaMemcpy(src, h_src.data(), img_n * sizeof(float), cudaMemcpyHostToDevice));

    FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.0f, 1, 0);

    /* Warm-up cycle first (lazy context settling). */
    for (int i = 0; i < 10; ++i) {
        CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &cfg, 0) == 0,
                   "leak warmup launch");
    }
    CUDA_OK(cudaDeviceSynchronize());

    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_before = 0, total = 0;
        CUDA_OK(cudaMemGetInfo(&free_before, &total));
        for (int i = 0; i < 25; ++i) {
            CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &cfg, 0) == 0,
                       "leak cycle launch");
        }
        CUDA_OK(cudaDeviceSynchronize());
        size_t free_after = 0;
        CUDA_OK(cudaMemGetInfo(&free_after, &total));
        CHECK_TRUE(free_after == free_before, "zero-leak: memGetInfo delta == 0");
        std::printf("PASS zero_leak cycle %d delta=%lld\n", cycle,
                    (long long)((long long)free_after - (long long)free_before));
    }

    CUDA_OK(cudaFree(src)); CUDA_OK(cudaFree(dst));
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

    /* Real white-balance work (3200K -> 6504K), NOT the identity fast path,
     * so the benchmark measures the pixel kernel itself. */
    FditWhiteBalanceConfig cfg = make_wb_cfg(3200.0f, 6504.0f, 0.0f, 1, 0);

    CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &cfg, 0) == 0,
               "perf warmup");
    CUDA_OK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_OK(cudaEventCreate(&t0));
    CUDA_OK(cudaEventCreate(&t1));

    float times_ms[5];
    for (int i = 0; i < 5; ++i) {
        CUDA_OK(cudaEventRecord(t0, 0));
        CHECK_TRUE(fdit_white_balance_apply_f32(src, dst, nullptr, nullptr, W, H, &cfg, 0) == 0,
                   "perf launch");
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
    CHECK_TRUE(median_ms < 1.8f, "26MP white balance under 1.8 ms");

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
    test_parity_ulp();
    test_directionality();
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

