/* FD-W30t standalone test: fdit_color_wheels Speed-of-Light path
 * (SFU exp2/log2/cbrt math + exact no-tint in-gamut OKLab bypass + coalesced
 * float4 4-pixel-per-thread vectorization + guarded opacity==0 D2D fast path,
 * all selected dynamically per call via FDIT_COLOR_WHEELS_LEGACY).
 *
 * Coverage:
 *  - Exhaustive parity vs FDIT_COLOR_WHEELS_LEGACY=1 AND an independent CPU
 *    FP64 reference across shapes {1x1, 3x2, 7x5, 33x19, 127x129, 512x384},
 *    sRGB & linear domains, tint==0 (no-tint bypass!) & heavy split-toning
 *    (gamut bisection!), power==1 & power!=1, mask / invert_mask / protect /
 *    opacity in {0, 0.5, 1.0}, in-place dst==src & out-of-place (bitwise
 *    identical), NaN/Inf/negative/>1 sanitization, and unaligned (+4B offset)
 *    src/dst pointers (scalar fallback path). max_abs <= 8e-3 hard bound.
 *  - Env semantics: unset == "0" selects SoL bitwise-identically; "1" selects
 *    the untouched legacy kernel.
 *  - Strict 0-ULP bitwise NaN preservation on protect_hit, m_eff==0 (mask==0,
 *    invert mask==1, NaN mask) and opacity==0 -- both in-place and out-of-place.
 *  - CUDA Graph capture + 5 NaN-poisoned replays bit-identical to the eager
 *    run (active grade out-of-place, active grade in-place, opacity==0).
 *  - Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B.
 *  - Interleaved ABBA 26MP (6240x4160) benchmark SoL vs legacy across 4
 *    realistic configs: (a) full CDL + split-toning sRGB, (b) CDL-only no-tint
 *    sRGB, (c) full CDL + split-toning linear in-place, (d) masked+protected
 *    50% sRGB.
 *
 * CUDA test hygiene: every device buffer is cudaMalloc'd + cudaMemcpyHostToDevice'd
 * (never a host vector pointer), every byte count is multiplied by sizeof(T),
 * output buffers are poisoned before graph capture & every replay, the pool is
 * warmed once before the delta==0 cycles, std::isnan/std::isinf guard every
 * float comparison and NaN bits are compared via uint32_t. Prints
 * "RESULT: N pass / M fail" and exits 0 iff M == 0. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_color_wheels.h"

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", (msg), __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e__)); ++g_fail; } } while (0)

static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float from_bits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

/* ------------------------------------------------------------------ */
/* Independent CPU FP64 reference (exact mirror of the kernel math).   */
/* ------------------------------------------------------------------ */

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
    /* Fixed-L gamut-safe chroma taper: mirrors the device 18-iteration bisection. */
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

/* ------------------------------------------------------------------ */
/* Config builders                                                     */
/* ------------------------------------------------------------------ */

static FditColorWheelsConfig base_cfg() {
    FditColorWheelsConfig c;
    fdit_color_wheels_default_config(&c);
    return c; /* power==1, sat==1, contrast==1, tints==0 -> all bypasses */
}

static FditColorWheelsConfig cdl_notint_cfg() {
    FditColorWheelsConfig c = base_cfg();
    c.slope[0] = 0.85f; c.slope[1] = 1.15f; c.slope[2] = 1.45f;
    c.offset[0] = -0.05f; c.offset[1] = 0.02f; c.offset[2] = 0.08f;
    c.power[0] = 1.25f; c.power[1] = 0.9f; c.power[2] = 1.6f; /* power != 1 */
    c.saturation = 1.45f;
    c.contrast = 1.35f;
    c.split_balance = 0.41f;
    c.opacity = 0.85f;
    return c; /* tints stay 0 -> exercises the no-tint in-gamut bypass */
}

static FditColorWheelsConfig split_cfg() {
    FditColorWheelsConfig c = cdl_notint_cfg();
    c.shadow_tint_a = -0.08f; c.shadow_tint_b = 0.05f;
    c.mid_tint_a = 0.03f;     c.mid_tint_b = -0.04f;
    c.high_tint_a = 0.10f;    c.high_tint_b = 0.07f; /* heavy split-toning */
    return c;                                       /* exercises gamut bisection */
}

/* ------------------------------------------------------------------ */
/* Exhaustive parity: SoL vs legacy vs FP64 ref, in-place vs out-of-place */
/* ------------------------------------------------------------------ */

struct CfgCase { const char* name; FditColorWheelsConfig cfg; bool use_mask; bool use_prot; };

static void run_parity(int W, int H, uint32_t seed, bool un_src, bool un_dst) {
    const size_t img_n   = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;
    const size_t img_bytes   = img_n * sizeof(float);
    const size_t plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, seed);
    fill_lcg(h_mask.data(), plane_n, seed ^ 0x9E3779B9u);
    fill_lcg(h_prot.data(), plane_n, seed ^ 0xDEADBEEFu);

    /* Sanitization specials: NaN / +-Inf / negative / >1 samples. */
    if (img_n >= 12) { h_src[3] = NAN; h_src[7] = INFINITY; h_src[10] = -2.0f; }
    if (img_n >= 31) { h_src[28] = -INFINITY; h_src[29] = 3e38f; h_src[30] = NAN; }
    /* Guaranteed protect hits carrying NaN payloads + signed zeros.
     * Pixel 9 needs plane_n >= 10 AND img_n >= 30 (h_src[9*3+2]). */
    if (plane_n >= 10 && img_n >= 30) {
        h_prot[5] = 1.0f;
        h_src[5 * 3 + 0] = NAN;
        h_src[5 * 3 + 1] = from_bits(0x7FC0DEADu); /* quiet-NaN payload */
        h_src[5 * 3 + 2] = from_bits(0x80000000u); /* -0.0 */
        h_prot[9] = 1.0f;
        h_src[9 * 3 + 2] = -NAN;
    }
    if (plane_n >= 22) { h_mask[20] = NAN; h_prot[21] = NAN; }

    float *src = nullptr, *dst_a = nullptr, *dst_b = nullptr, *dst_c = nullptr,
          *mask = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src,  (img_n + 4) * sizeof(float))); /* slack for +4B offsets */
    CU(cudaMalloc(&dst_a, (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&dst_b, (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&dst_c, (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&mask, plane_n * sizeof(float)));
    CU(cudaMalloc(&prot, plane_n * sizeof(float)));

    float* srcp  = src  + (un_src ? 1 : 0);
    float* dstap = dst_a + (un_dst ? 1 : 0);

    /* Upload/download through the ACTUAL (possibly +4B-offset) pointers the
     * kernels see, never through the raw allocation base. */
    CU(cudaMemcpy(srcp,  h_src.data(),  img_bytes,   cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    std::vector<CfgCase> cases;
    cases.push_back({ "default",     base_cfg(),    true, true });
    cases.push_back({ "cdl_notint",  cdl_notint_cfg(), true, true });
    cases.push_back({ "split",       split_cfg(),   true, true });
    { FditColorWheelsConfig c = split_cfg(); c.invert_mask = 1;      cases.push_back({ "split_inv",   c, true, true }); }
    { FditColorWheelsConfig c = split_cfg(); c.input_is_linear = 1;  cases.push_back({ "split_lin",   c, true, true }); }
    { FditColorWheelsConfig c = split_cfg(); c.opacity = 0.5f;       cases.push_back({ "split_op50",  c, true, true }); }
    { FditColorWheelsConfig c = split_cfg(); c.opacity = 0.0f;       cases.push_back({ "split_op0",   c, true, true }); }
    cases.push_back({ "nomask_split", split_cfg(), false, false });

    double worst_ref_a = 0.0, worst_ref_b = 0.0, worst_ab = 0.0;
    int viol_ref = 0, viol_legacy = 0, viol_ab = 0, viol_ip = 0, viol_ulp = 0;

    for (const CfgCase& cc : cases) {
        const FditColorWheelsConfig& cfg = cc.cfg;
        float* mp = cc.use_mask ? mask : nullptr;
        float* pp = cc.use_prot ? prot : nullptr;

        /* Poison every destination with NaN bit patterns before each run. */
        CU(cudaMemset(dstap, 0xFF, img_bytes));
        CU(cudaMemset(dst_b, 0xFF, img_bytes));
        CU(cudaMemset(dst_c, 0xFF, img_bytes));

        /* SoL out-of-place (env unset). */
        unsetenv("FDIT_COLOR_WHEELS_LEGACY");
        CHECK(fdit_color_wheels_apply_rgb_f32(srcp, mp, pp, dstap, W, H, &cfg, 0) == 0, "parity SoL launch");
        CU(cudaDeviceSynchronize());

        /* Legacy out-of-place (FDIT_COLOR_WHEELS_LEGACY=1). */
        setenv("FDIT_COLOR_WHEELS_LEGACY", "1", 1);
        CHECK(fdit_color_wheels_apply_rgb_f32(srcp, mp, pp, dst_b, W, H, &cfg, 0) == 0, "parity legacy launch");
        CU(cudaDeviceSynchronize());
        unsetenv("FDIT_COLOR_WHEELS_LEGACY");

        /* SoL in-place: preload a dedicated buffer with an exact copy of src,
         * then apply with dst == src (the SAME pointer => true in-place). */
        float* ip_buf = dst_c + (un_dst ? 1 : 0);
        CU(cudaMemset(ip_buf, 0xFF, img_bytes));
        CU(cudaMemcpyAsync(ip_buf, srcp, img_bytes, cudaMemcpyDeviceToDevice, 0));
        CU(cudaStreamSynchronize(0));
        CHECK(fdit_color_wheels_apply_rgb_f32(ip_buf, mp, pp, ip_buf, W, H, &cfg, 0) == 0, "parity in-place launch");
        CU(cudaDeviceSynchronize());

        std::vector<float> h_a(img_n), h_b(img_n), h_c(img_n);
        CU(cudaMemcpy(h_a.data(), dstap, img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_b.data(), dst_b, img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_c.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));

        for (size_t p = 0; p < plane_n; ++p) {
            const float* spx = h_src.data() + p * 3;
            const float* apx = h_a.data() + p * 3;
            const float* bpx = h_b.data() + p * 3;
            const float* cpx = h_c.data() + p * 3;

            const bool ph = cc.use_prot && std::isfinite(h_prot[p]) && (h_prot[p] >= cfg.protect_thresh);
            const double m_raw = cc.use_mask ? (double)h_mask[p] : 1.0;
            const double m = std::isfinite(m_raw) ? m_raw : 0.0; /* non-finite mask -> zero weight */
            double m_eff = cfg.invert_mask ? (1.0 - m) : m;
            if (m_eff < 0.0) m_eff = 0.0;
            if (m_eff > 1.0) m_eff = 1.0;

            if (ph || m_eff <= 0.0 || cfg.opacity <= 0.0) {
                /* Strict 0-ULP: bitwise identity with the raw source bits in
                 * ALL three runs (SoL oop, legacy oop, SoL in-place). */
                for (int k = 0; k < 3; ++k) {
                    if (bits(spx[k]) != bits(apx[k])) ++viol_ulp;
                    if (bits(spx[k]) != bits(bpx[k])) ++viol_ulp;
                    if (bits(spx[k]) != bits(cpx[k])) ++viol_ulp;
                }
            } else {
                float exp_px[3];
                cw_ref_graded(spx, m_eff * (double)cfg.opacity, cfg, exp_px);
                for (int k = 0; k < 3; ++k) {
                    if (!std::isfinite(apx[k])) { ++viol_ref; continue; }
                    if (!std::isfinite(bpx[k])) { ++viol_legacy; continue; }
                    const double da = std::fabs((double)apx[k] - (double)exp_px[k]);
                    const double db = std::fabs((double)bpx[k] - (double)exp_px[k]);
                    const double dab = std::fabs((double)apx[k] - (double)bpx[k]);
                    if (da > worst_ref_a) worst_ref_a = da;
                    if (db > worst_ref_b) worst_ref_b = db;
                    if (dab > worst_ab)   worst_ab   = dab;
                    if (da > 8e-3) ++viol_ref;
                    if (db > 8e-3) ++viol_legacy;
                    if (dab > 8e-3) ++viol_ab;
                    /* In-place must be BITWISE identical to out-of-place. */
                    if (bits(apx[k]) != bits(cpx[k])) ++viol_ip;
                }
            }
        }
    }

    CHECK(viol_ref == 0,    "parity vs FP64 reference (<= 8e-3)");
    CHECK(viol_legacy == 0, "parity vs legacy kernel (<= 8e-3)");
    CHECK(viol_ab == 0,     "SoL vs legacy diff (<= 8e-3)");
    CHECK(viol_ip == 0,     "in-place bitwise identical to out-of-place");
    CHECK(viol_ulp == 0,    "strict 0-ULP passthrough bitwise preservation");

    std::printf("INFO parity %dx%d%s%s worst_ref=%.3e worst_legacy=%.3e worst_sol_vs_legacy=%.3e\n",
                W, H, un_src ? " unaligned-src" : "", un_dst ? " unaligned-dst" : "",
                worst_ref_a, worst_ref_b, worst_ab);

    CU(cudaFree(src)); CU(cudaFree(dst_a)); CU(cudaFree(dst_b)); CU(cudaFree(dst_c));
    CU(cudaFree(mask)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Env semantics: unset == "0" selects SoL bitwise-identically.        */
/* ------------------------------------------------------------------ */

static void test_env_semantics() {
    const int W = 7, H = 5;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n);
    fill_lcg(h_src.data(), img_n, 31u);
    fill_lcg(h_mask.data(), plane_n, 32u);

    float *src = nullptr, *dst1 = nullptr, *dst2 = nullptr, *dst3 = nullptr, *mask = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst1, img_bytes));
    CU(cudaMalloc(&dst2, img_bytes)); CU(cudaMalloc(&dst3, img_bytes));
    CU(cudaMalloc(&mask, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));

    const FditColorWheelsConfig cfg = split_cfg();

    unsetenv("FDIT_COLOR_WHEELS_LEGACY"); /* SoL path */
    CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, nullptr, dst1, W, H, &cfg, 0) == 0, "env: unset launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_COLOR_WHEELS_LEGACY", "0", 1); /* must also select SoL */
    CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, nullptr, dst2, W, H, &cfg, 0) == 0, "env: '0' launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_COLOR_WHEELS_LEGACY", "1", 1); /* legacy kernel */
    CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, nullptr, dst3, W, H, &cfg, 0) == 0, "env: '1' launch");
    CU(cudaDeviceSynchronize());
    unsetenv("FDIT_COLOR_WHEELS_LEGACY");

    std::vector<float> h1(img_n), h2(img_n), h3(img_n);
    CU(cudaMemcpy(h1.data(), dst1, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h2.data(), dst2, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h3.data(), dst3, img_bytes, cudaMemcpyDeviceToHost));

    int mism = 0;
    for (size_t i = 0; i < img_n; ++i) {
        if (bits(h1[i]) != bits(h2[i])) ++mism; /* unset == "0" bitwise */
        if (std::isnan(h3[i]) || std::isinf(h3[i])) ++mism; /* legacy output finite */
    }
    CHECK(mism == 0, "env semantics: unset=='0' bitwise identical + legacy finite");
    std::printf("PASS env_semantics\n");

    CU(cudaFree(src)); CU(cudaFree(dst1)); CU(cudaFree(dst2)); CU(cudaFree(dst3)); CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */
/* Strict 0-ULP bitwise NaN preservation (protect / m_eff==0 / op==0). */
/* ------------------------------------------------------------------ */

static void test_ulp_bitwise() {
    const int W = 8, H = 4; /* 32 pixels */
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 55u);
    fill_lcg(h_mask.data(), plane_n, 56u);
    fill_lcg(h_prot.data(), plane_n, 57u);

    /* Pixel 3: protect hit carrying NaN payload / Inf / -0.0 bits. */
    h_prot[3] = 1.0f;
    h_src[3 * 3 + 0] = NAN;
    h_src[3 * 3 + 1] = INFINITY;
    h_src[3 * 3 + 2] = from_bits(0x80000000u); /* -0.0 */
    /* Pixel 7: explicit zero mask weight -> m_eff == 0 passthrough. */
    h_mask[7] = 0.0f;
    h_src[7 * 3 + 0] = NAN;
    h_src[7 * 3 + 2] = from_bits(0x7FC0DEADu);
    /* Pixel 11: invert_mask=1 with mask==1 -> m_eff == 0 passthrough. */
    h_mask[11] = 1.0f;
    h_src[11 * 3 + 1] = -NAN;
    /* Pixel 15: non-finite mask -> zero weight passthrough. */
    h_mask[15] = NAN;
    h_src[15 * 3 + 2] = from_bits(0xFFC00001u); /* NaN payload */

    float *src = nullptr, *dst_oop = nullptr, *dst_ip = nullptr, *mask = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_oop, img_bytes));
    CU(cudaMalloc(&dst_ip, img_bytes)); CU(cudaMalloc(&mask, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    const FditColorWheelsConfig cfg = split_cfg();               /* invert_mask == 0 */
    FditColorWheelsConfig cfg_inv = split_cfg(); cfg_inv.invert_mask = 1;

    /* Out-of-place: poison then apply; protected/zero-weight pixels bitwise. */
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_oop, W, H, &cfg, 0) == 0, "ulp oop launch");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_oop(img_n);
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));

    /* In-place: preload exact src copy into dst_ip, then apply with
     * dst == src (the SAME pointer => true in-place), same bitwise checks. */
    CU(cudaMemcpyAsync(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
    CU(cudaStreamSynchronize(0));
    CHECK(fdit_color_wheels_apply_rgb_f32(dst_ip, mask, prot, dst_ip, W, H, &cfg, 0) == 0, "ulp ip launch");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip(img_n);
    CU(cudaMemcpy(h_ip.data(), dst_ip, img_bytes, cudaMemcpyDeviceToHost));

    const int prot_px[1]   = { 3 };        /* protect_hit */
    const int zero_px[1]   = { 7 };        /* mask == 0   */
    const int nanm_px[1]   = { 15 };       /* NaN mask    */
    int bad = 0;
    for (int px : prot_px) for (int k = 0; k < 3; ++k) {
        if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++bad;
        if (bits(h_ip[px * 3 + k])  != bits(h_src[px * 3 + k])) ++bad;
    }
    for (int px : zero_px) for (int k = 0; k < 3; ++k) {
        if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++bad;
        if (bits(h_ip[px * 3 + k])  != bits(h_src[px * 3 + k])) ++bad;
    }
    for (int px : nanm_px) for (int k = 0; k < 3; ++k) {
        if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++bad;
        if (bits(h_ip[px * 3 + k])  != bits(h_src[px * 3 + k])) ++bad;
    }
    CHECK(bad == 0, "protect_hit / m_eff==0 / NaN-mask bitwise NaN preservation (oop + ip)");

    /* invert_mask=1 with mask==1 at pixel 11 -> m_eff == 0 passthrough. */
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_oop, W, H, &cfg_inv, 0) == 0, "ulp inv oop launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));
    int bad_inv = 0;
    for (int k = 0; k < 3; ++k) {
        if (bits(h_oop[11 * 3 + k]) != bits(h_src[11 * 3 + k])) ++bad_inv;
    }
    CHECK(bad_inv == 0, "invert mask==1 m_eff==0 bitwise passthrough");

    /* opacity == 0: whole image bitwise passthrough, oop AND in-place. */
    FditColorWheelsConfig cfg_op0 = split_cfg(); cfg_op0.opacity = 0.0f;
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_oop, W, H, &cfg_op0, 0) == 0, "ulp op0 oop launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));
    int bad_op0 = 0;
    for (size_t i = 0; i < img_n; ++i) {
        if (bits(h_oop[i]) != bits(h_src[i])) ++bad_op0;
    }
    CHECK(bad_op0 == 0, "opacity==0 out-of-place bitwise passthrough everywhere");

    CU(cudaMemcpyAsync(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
    CU(cudaStreamSynchronize(0));
    CHECK(fdit_color_wheels_apply_rgb_f32(dst_ip, mask, prot, dst_ip, W, H, &cfg_op0, 0) == 0, "ulp op0 ip launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_ip.data(), dst_ip, img_bytes, cudaMemcpyDeviceToHost));
    int bad_op0_ip = 0;
    for (size_t i = 0; i < img_n; ++i) {
        if (bits(h_ip[i]) != bits(h_src[i])) ++bad_op0_ip;
    }
    CHECK(bad_op0_ip == 0, "opacity==0 in-place buffer untouched (zero launches)");

    std::printf("PASS ulp_bitwise\n");
    CU(cudaFree(src)); CU(cudaFree(dst_oop)); CU(cudaFree(dst_ip)); CU(cudaFree(mask)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* CUDA Graph capture + 5 NaN-poisoned replays bit-identical to eager. */
/* ------------------------------------------------------------------ */

static void test_graph() {
    const int W = 32, H = 24;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 71u);
    fill_lcg(h_mask.data(), plane_n, 72u);
    fill_lcg(h_prot.data(), plane_n, 73u);

    float *src = nullptr, *dst_e = nullptr, *dst_g = nullptr, *ip_buf = nullptr,
          *mask = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_e, img_bytes));
    CU(cudaMalloc(&dst_g, img_bytes)); CU(cudaMalloc(&ip_buf, img_bytes));
    CU(cudaMalloc(&mask, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));

    /* ---- (1) Active grade out-of-place: eager reference bits. ---- */
    const FditColorWheelsConfig cfg = split_cfg();
    unsetenv("FDIT_COLOR_WHEELS_LEGACY");
    CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_e, W, H, &cfg, 0) == 0, "graph eager oop");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ref(img_n);
    CU(cudaMemcpy(h_ref.data(), dst_e, img_bytes, cudaMemcpyDeviceToHost));

    /* Poison BEFORE capture. */
    CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap = fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_g, W, H, &cfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap == 0 && graph != nullptr, "graph capture oop rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<float> h_rep(img_n);
    for (int r = 1; r <= 5; ++r) {
        /* Poison with NaN bits BEFORE every replay. */
        CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(h_rep.data(), dst_g, img_bytes, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i) {
            if (bits(h_rep[i]) != bits(h_ref[i])) ++mism;
        }
        CHECK(mism == 0, "graph oop replay bitwise identical to eager (poisoned)");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    /* ---- (2) Active grade in-place under capture. ---- */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));
    /* Eager in-place reference (dst == src: the SAME pointer). */
    CHECK(fdit_color_wheels_apply_rgb_f32(ip_buf, mask, prot, ip_buf, W, H, &cfg, 0) == 0, "graph eager ip");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip_ref(img_n);
    CU(cudaMemcpy(h_ip_ref.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));

    /* Restore ip_buf to the pristine src copy before capture. */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));

    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_ip = fdit_color_wheels_apply_rgb_f32(ip_buf, mask, prot, ip_buf, W, H, &cfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap_ip == 0 && graph != nullptr, "graph capture ip rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int r = 1; r <= 5; ++r) {
        /* Restore pristine input + poison-free deterministic state per replay. */
        CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(h_rep.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i) {
            if (bits(h_rep[i]) != bits(h_ip_ref[i])) ++mism;
        }
        CHECK(mism == 0, "graph ip replay bitwise identical to eager in-place");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    /* ---- (3) opacity == 0 fast path under capture (D2D memcpy node). ---- */
    FditColorWheelsConfig cfg_op0 = split_cfg(); cfg_op0.opacity = 0.0f;
    /* Eager reference: D2D copy => dst bits == src bits exactly. */
    CU(cudaMemsetAsync(dst_e, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));
    CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_e, W, H, &cfg_op0, stream) == 0, "graph eager op0");
    CU(cudaStreamSynchronize(stream));

    CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_op0 = fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst_g, W, H, &cfg_op0, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap_op0 == 0 && graph != nullptr, "graph capture op0 rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int r = 1; r <= 5; ++r) {
        CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream)); /* poison with NaN bits */
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(h_rep.data(), dst_g, img_bytes, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i) {
            if (bits(h_rep[i]) != bits(h_src[i])) ++mism; /* must equal pristine src bits */
        }
        CHECK(mism == 0, "graph op0 replay bitwise == src bits (poisoned)");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    std::printf("PASS graph\n");
    CU(cudaStreamDestroy(stream));
    CU(cudaFree(src)); CU(cudaFree(dst_e)); CU(cudaFree(dst_g)); CU(cudaFree(ip_buf));
    CU(cudaFree(mask)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B.          */
/* ------------------------------------------------------------------ */

static void test_zero_leak() {
    const int W = 128, H = 96;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 81u);
    fill_lcg(h_mask.data(), plane_n, 82u);
    fill_lcg(h_prot.data(), plane_n, 83u);

    float *src = nullptr, *dst = nullptr, *mask = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&mask, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    const FditColorWheelsConfig cfg = split_cfg();

    /* Warm-up cycles first (lazy context settling) for BOTH paths. */
    unsetenv("FDIT_COLOR_WHEELS_LEGACY");
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &cfg, 0) == 0, "leak warmup SoL");
    }
    setenv("FDIT_COLOR_WHEELS_LEGACY", "1", 1);
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &cfg, 0) == 0, "leak warmup legacy");
    }
    unsetenv("FDIT_COLOR_WHEELS_LEGACY");
    /* Warm the opacity==0 fast path too. */
    { FditColorWheelsConfig c0 = cfg; c0.opacity = 0.0f;
      CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &c0, 0) == 0, "leak warmup op0"); }
    CU(cudaDeviceSynchronize());

    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_before = 0, total = 0;
        CU(cudaMemGetInfo(&free_before, &total));
        for (int i = 0; i < 13; ++i) { /* SoL */
            CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &cfg, 0) == 0, "leak cycle SoL");
        }
        setenv("FDIT_COLOR_WHEELS_LEGACY", "1", 1);
        for (int i = 0; i < 12; ++i) { /* legacy */
            CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &cfg, 0) == 0, "leak cycle legacy");
        }
        unsetenv("FDIT_COLOR_WHEELS_LEGACY");
        { FditColorWheelsConfig c0 = cfg; c0.opacity = 0.0f; /* D2D fast path */
          CHECK(fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &c0, 0) == 0, "leak cycle op0"); }
        CU(cudaDeviceSynchronize());
        size_t free_after = 0;
        CU(cudaMemGetInfo(&free_after, &total));
        CHECK(free_after == free_before, "zero-leak: memGetInfo delta == 0");
        std::printf("INFO zero_leak cycle %d delta=%lld\n", cycle,
                    (long long)((long long)free_after - (long long)free_before));
    }

    std::printf("PASS zero_leak\n");
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Interleaved ABBA 26MP benchmark: SoL vs legacy across 4 configs.   */
/* ------------------------------------------------------------------ */

static float median_of(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static float time_one(float* src, const float* h_restore, bool restore_src,
                      float* mask, float* prot, float* dst, int W, int H,
                      const FditColorWheelsConfig& cfg, bool legacy) {
    if (restore_src) { /* reset in-place state OUTSIDE the timed region */
        const size_t img_bytes = (size_t)W * H * 3 * sizeof(float);
        CU(cudaMemcpyAsync(src, h_restore, img_bytes, cudaMemcpyHostToDevice, 0));
        CU(cudaStreamSynchronize(0));
    }
    if (legacy) setenv("FDIT_COLOR_WHEELS_LEGACY", "1", 1);
    else        unsetenv("FDIT_COLOR_WHEELS_LEGACY");

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
    CU(cudaEventRecord(t0, 0));
    const int rc = fdit_color_wheels_apply_rgb_f32(src, mask, prot, dst, W, H, &cfg, 0);
    CU(cudaEventRecord(t1, 0));
    CU(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CU(cudaEventElapsedTime(&ms, t0, t1));
    CU(cudaEventDestroy(t0)); CU(cudaEventDestroy(t1));
    CHECK(rc == 0, "bench launch rc==0");
    return ms;
}

static void test_bench_26mp() {
    const int W = 6240, H = 4160; /* ~26 MP */
    const size_t img_n = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 2026u);
    fill_lcg(h_mask.data(), plane_n, 2027u);
    fill_lcg(h_prot.data(), plane_n, 2028u);
    for (size_t p = 5; p < plane_n; p += 7u) h_prot[p] = 1.0f; /* guaranteed protect hits */

    float *src = nullptr, *dst = nullptr, *mask = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&mask, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    struct BenchCase { const char* name; FditColorWheelsConfig cfg; bool use_mask; bool use_prot; bool inplace; };
    std::vector<BenchCase> cases;
    { FditColorWheelsConfig c = split_cfg();      cases.push_back({ "a_full_cdl_split_srgb",     c, false, false, false }); }
    { FditColorWheelsConfig c = cdl_notint_cfg(); cases.push_back({ "b_cdl_notint_srgb",         c, false, false, false }); }
    { FditColorWheelsConfig c = split_cfg(); c.input_is_linear = 1; cases.push_back({ "c_full_cdl_split_linear_inplace", c, false, false, true }); }
    { FditColorWheelsConfig c = split_cfg(); c.opacity = 0.5f; cases.push_back({ "d_masked_protected_50pct_srgb", c, true, true, false }); }
    /* Realistic photo-grade: mild CDL, no tint, in-gamut -> exercises the
     * exact no-tint in-gamut bypass as the dominant hot path. */
    { FditColorWheelsConfig c = base_cfg();
      c.slope[0] = 1.02f; c.slope[1] = 1.0f; c.slope[2] = 0.985f;
      c.offset[0] = 0.005f; c.offset[2] = -0.004f;
      c.saturation = 1.08f; c.contrast = 1.05f; c.opacity = 1.0f;
      cases.push_back({ "e_photo_notint_srgb", c, false, false, false }); }

    const int ROUNDS = 7;
    for (const BenchCase& bc : cases) {
        float* mp = bc.use_mask ? mask : nullptr;
        float* pp = bc.use_prot ? prot : nullptr;
        float* dp = bc.inplace ? src : dst;

        std::vector<float> sol_samples, leg_samples;
        sol_samples.reserve(ROUNDS * 2); leg_samples.reserve(ROUNDS * 2);
        for (int r = 0; r < ROUNDS; ++r) {
            /* Interleaved ABBA ordering cancels drift/thermal bias. */
            sol_samples.push_back(time_one(src, h_src.data(), bc.inplace, mp, pp, dp, W, H, bc.cfg, false));
            leg_samples.push_back(time_one(src, h_src.data(), bc.inplace, mp, pp, dp, W, H, bc.cfg, true));
            leg_samples.push_back(time_one(src, h_src.data(), bc.inplace, mp, pp, dp, W, H, bc.cfg, true));
            sol_samples.push_back(time_one(src, h_src.data(), bc.inplace, mp, pp, dp, W, H, bc.cfg, false));
        }
        const float sol_ms = median_of(sol_samples);
        const float leg_ms = median_of(leg_samples);

        /* Final-state sanity: every output sample finite. */
        std::vector<float> h_dump(img_n);
        CU(cudaMemcpy(h_dump.data(), dp, img_bytes, cudaMemcpyDeviceToHost));
        size_t nonfinite = 0;
        for (size_t i = 0; i < img_n; ++i) {
            if (std::isnan(h_dump[i]) || std::isinf(h_dump[i])) ++nonfinite;
        }
        CHECK(nonfinite == 0, "bench output all finite");

        std::printf("INFO bench26mp %s: SoL=%.3f ms legacy=%.3f ms speedup=%.3fx\n",
                    bc.name, sol_ms, leg_ms, leg_ms / sol_ms);
        /* Loose regression guard: SoL must not be dramatically slower than
         * the legacy kernel on any realistic config. */
        CHECK(sol_ms <= leg_ms * 1.30f, "bench26mp SoL not a regression vs legacy");
    }

    std::printf("PASS bench_26mp\n");
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */

int main() {
    test_env_semantics();
    test_ulp_bitwise();

    const int shapes[][2] = { { 1, 1 }, { 3, 2 }, { 7, 5 }, { 33, 19 }, { 127, 129 }, { 512, 384 } };
    uint32_t seed = 1000u;
    for (const auto& sh : shapes) {
        run_parity(sh[0], sh[1], seed++, false, false);
    }
    /* Unaligned (+4B offset) pointer variants -> scalar fallback path. */
    run_parity(33, 19, seed++, true, false);   /* unaligned src */
    run_parity(33, 19, seed++, false, true);   /* unaligned dst */
    run_parity(7, 5,  seed++, true, true);     /* both unaligned */

    test_graph();
    test_zero_leak();
    test_bench_26mp();

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
