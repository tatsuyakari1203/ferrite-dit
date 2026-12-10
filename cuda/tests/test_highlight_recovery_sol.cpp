/* FD-W31a standalone test: fdit_highlight_recovery Speed-of-Light path
 * (stage-for-stage mirror of the legacy kernel math with SFU exp2/log2 fast
 * math plus one-pixel-per-thread grid-stride IO at full occupancy, host-
 * precomputed reciprocals, a guarded neutral/op0 D2D fast path and an exact
 * hoisted Horner-cubic gamut bisection expanded only inside if(!in_gamut),
 * all selected dynamically per call via FDIT_HIGHLIGHT_RECOVERY_LEGACY).
 *
 * Coverage:
 *  - Exhaustive parity vs FDIT_HIGHLIGHT_RECOVERY_LEGACY=1 AND an independent
 *    CPU FP64 reference across shapes {1x1, 3x2, 7x5, 33x19, 127x129, 512x384},
 *    sRGB & linear domains, default / extreme / hue-shift configs, masked vs
 *    null-mask runs, in-place dst==src & out-of-place (bitwise identical),
 *    NaN/Inf/negative/>1 sanitization, and +4B-offset src/dst pointers.
 *    max_abs <= 3e-5 hard bound vs BOTH the FP64 reference and the legacy kernel.
 *  - Env semantics: unset == "0" selects SoL bitwise-identically; "1" selects
 *    the untouched legacy kernel (parity within 3e-5, finite output).
 *  - Strict 0-ULP fast paths (bitwise via uint32_t): opacity==0, neutral config,
 *    zero/NaN/Inf mask gating, invert_mask complement, NULL mask == all-ones
 *    mask -- incl. NaN payloads, Inf and -0.0 bits surviving verbatim -- both
 *    out-of-place and in-place; plus the guarded neutral/op0 D2D fast path
 *    (null mask) producing a verbatim bit copy without any kernel launch.
 *  - Validation/ABI regression lock: -1 / -2 / in-place-allowed rc codes on
 *    BOTH the SoL and the legacy path.
 *  - CUDA Graph capture + 5 NaN-poisoned replays bit-identical to the eager
 *    run (out-of-place, in-place, and the captured D2D fast-path memcpy node).
 *  - Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B on both paths.
 *  - Interleaved ABBA 26MP (6240x4160) benchmark SoL vs legacy across 4
 *    realistic configs: (a) default masked sRGB, (b) default no-mask sRGB,
 *    (c) extreme linear in-place masked, (d) hue-shift masked sRGB.
 *
 * CUDA test hygiene: every device buffer is cudaMalloc'd + cudaMemcpyHostToDevice'd
 * (never a host vector pointer passed to a kernel), every byte count is multiplied
 * by sizeof(T), output buffers are qNaN-poisoned before graph capture & every
 * replay, the pool is warmed once before the delta==0 cycles, std::isnan/
 * std::isinf guard every float comparison and NaN bits are compared via uint32_t.
 * Prints "RESULT: N pass / M fail" and exits 0 iff M == 0. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_highlight_recovery.h"

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", (msg), __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e__)); ++g_fail; } } while (0)

static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

/* ------------------------------------------------------------------ */
/* Independent CPU FP64 reference (exact mirror of the device pipeline */
/* stage-for-stage, identical to the golden test's reference).        */
/* ------------------------------------------------------------------ */

static double hr_cbrt_d(double x) { return (x >= 0.0) ? std::cbrt(x) : -std::cbrt(-x); }

static void hr_rgb_to_oklab_d(double r, double g, double b, double& L, double& a, double& bb) {
    double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    double lc = hr_cbrt_d(l), mc = hr_cbrt_d(m), sc = hr_cbrt_d(s);
    L = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
    a = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
    bb = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
}

static void hr_oklab_to_rgb_d(double L, double a, double bb, double& r, double& g, double& bl) {
    double lc = L + 0.3963377774 * a + 0.2158037573 * bb;
    double mc = L - 0.1055613458 * a - 0.0638541728 * bb;
    double sc = L - 0.0894841775 * a - 1.2914855480 * bb;
    double l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

static bool hr_in_gamut_d(double r, double g, double b) {
    return std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && r >= -1e-6 && g >= -1e-6 && b >= -1e-6 &&
           r <= 1.0 + 1e-6 && g <= 1.0 + 1e-6 && b <= 1.0 + 1e-6;
}

static double hr_srgb_to_lin_d(double u) {
    u = std::max(u, 0.0);
    return (u <= 0.04045) ? u / 12.92 : std::pow((u + 0.055) / 1.055, 2.4);
}
static double hr_lin_to_srgb_d(double u) {
    u = std::max(u, 0.0);
    return (u <= 0.0031308) ? 12.92 * u : 1.055 * std::pow(u, 1.0 / 2.4) - 0.055;
}

static double hr_smoothstep_d(double e0, double e1, double x) {
    double t = std::min(std::max((x - e0) / (e1 - e0), 0.0), 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/* Mirror of the device kernel for one pixel; mask_p may be null (full strength). */
static void hr_ref_apply_pixel(const float* src, const float* mask_p, float* dst, const FditHighlightRecoveryConfig& c,
                               double cos_sh, double sin_sh, double cos_hl, double sin_hl) {
    const bool neutral_cfg = (c.opacity <= 0.0) ||
                             (c.highlight_compress <= 0.0f && c.shadow_lift == 0.0f &&
                              c.shadow_sat == 0.0f && c.highlight_sat == 0.0f);
    float m_s = 1.0f;
    if (mask_p != nullptr) {
        const float mr = *mask_p;
        m_s = std::isfinite(mr) ? std::min(std::max(mr, 0.0f), 1.0f) : 0.0f;
    }
    const float m_eff = c.invert_mask ? (1.0f - m_s) : m_s;

    if (neutral_cfg || m_eff <= 0.0f) { std::memcpy(dst, src, 3 * sizeof(float)); return; } /* raw bit copy */

    const float orig_r = src[0], orig_g = src[1], orig_b = src[2];
    auto san = [](float v) { return std::isfinite(v) ? std::min(std::max(v, 0.0f), 1.0f) : 0.0f; };
    double r = san(orig_r), g = san(orig_g), b = san(orig_b);
    const double sr = r, sg = g, sb = b; /* sanitized [0,1] originals mirror the device blend base */
    if (!c.is_linear) { r = hr_srgb_to_lin_d(r); g = hr_srgb_to_lin_d(g); b = hr_srgb_to_lin_d(b); }

    const double Y0 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    double Y = Y0;

    if (c.shadow_lift != 0.0f && Y < c.shadow_pivot) {
        const double t = std::min(std::max(Y / c.shadow_pivot, 0.0), 1.0);
        const double bump = 4.0 * t * (1.0 - t);
        Y *= 1.0 + c.shadow_lift * bump * m_eff;
        Y = std::min(std::max(Y, 0.0), 1.0);
    }

    if (c.highlight_compress > 0.0f && Y > c.highlight_pivot) {
        const double knee_hi = std::min(static_cast<double>(c.highlight_pivot) + static_cast<double>(c.rolloff_knee), 1.0);
        const double w_eng = hr_smoothstep_d(c.highlight_pivot, knee_hi, Y);
        const double span = 1.0 - c.highlight_pivot;
        const double u = (Y - c.highlight_pivot) / span;
        const double y_shoulder = c.highlight_pivot + span * (u / (1.0 + u));
        Y += (y_shoulder - Y) * c.highlight_compress * w_eng * m_eff;
    }

    double s = Y / std::max(Y0, 1e-6);
    s = std::min(std::max(s, 0.0), 4.0);
    r *= s; g *= s; b *= s;

    double rr, gg, bb2;
    if (c.shadow_sat > 0.0f || c.highlight_sat > 0.0f) {
        double L, a_c, b_c; hr_rgb_to_oklab_d(r, g, b, L, a_c, b_c);
        const double lo_s = std::max(static_cast<double>(c.shadow_pivot) - static_cast<double>(c.rolloff_knee), 0.0);
        const double hi_s = std::min(static_cast<double>(c.shadow_pivot) + static_cast<double>(c.rolloff_knee), 1.0);
        const double lo_h = std::max(static_cast<double>(c.highlight_pivot) - static_cast<double>(c.rolloff_knee), 0.0);
        const double hi_h = std::min(static_cast<double>(c.highlight_pivot) + static_cast<double>(c.rolloff_knee), 1.0);
        double ws = 1.0 - hr_smoothstep_d(lo_s, hi_s, Y);
        double wh = hr_smoothstep_d(lo_h, hi_h, Y);
        ws *= 1.0 - 0.5 * c.split_balance;
        wh *= 1.0 + 0.5 * c.split_balance;
        const double amp_a = 0.25 * m_eff * (c.shadow_sat * ws * cos_sh + c.highlight_sat * wh * cos_hl);
        const double amp_b = 0.25 * m_eff * (c.shadow_sat * ws * sin_sh + c.highlight_sat * wh * sin_hl);
        a_c += amp_a; b_c += amp_b;
        { /* 22-iter fixed-L chroma bisection mirroring the device */
          double tr, tg, tb; hr_oklab_to_rgb_d(L, a_c, b_c, tr, tg, tb);
          if (!hr_in_gamut_d(tr, tg, tb)) {
              double lo = 0.0, hi = 1.0;
              for (int i = 0; i < 22; ++i) {
                  double mid = 0.5 * (lo + hi); hr_oklab_to_rgb_d(L, a_c * mid, b_c * mid, tr, tg, tb);
                  if (hr_in_gamut_d(tr, tg, tb)) lo = mid; else hi = mid;
              }
              a_c *= lo; b_c *= lo;
          } }
        hr_oklab_to_rgb_d(L, a_c, b_c, rr, gg, bb2);
    } else {
        rr = r; gg = g; bb2 = b;
    }

    if (!c.is_linear) { rr = hr_lin_to_srgb_d(rr); gg = hr_lin_to_srgb_d(gg); bb2 = hr_lin_to_srgb_d(bb2); }

    const double op = c.opacity, inv_op = 1.0 - op;
    auto fin = [](double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; };
    dst[0] = static_cast<float>(fin(sr * inv_op + rr * op));
    dst[1] = static_cast<float>(fin(sg * inv_op + gg * op));
    dst[2] = static_cast<float>(fin(sb * inv_op + bb2 * op));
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

static FditHighlightRecoveryConfig hr_base_cfg() {
    FditHighlightRecoveryConfig c;
    fdit_highlight_recovery_default_config(&c);
    return c;
}

static FditHighlightRecoveryConfig hr_extreme_cfg() { /* every knob at an aggressive validated extreme */
    FditHighlightRecoveryConfig c = hr_base_cfg();
    c.highlight_compress = 1.0f; c.highlight_pivot = 0.5f; c.rolloff_knee = 0.5f;
    c.shadow_lift = 0.5f;       c.shadow_pivot = 0.45f;   c.shadow_hue_deg = 180.0f;
    c.shadow_sat = 1.0f;        c.highlight_hue_deg = -90.0f; c.highlight_sat = 1.0f;
    c.split_balance = -1.0f;    c.opacity = 0.5f;
    return c;
}

static FditHighlightRecoveryConfig hr_hue_cfg() { /* shifted hues + asymmetric split balance */
    FditHighlightRecoveryConfig c = hr_base_cfg();
    c.shadow_hue_deg = 12.0f; c.highlight_hue_deg = -30.0f;
    c.shadow_sat = 0.6f; c.highlight_sat = 0.5f; c.split_balance = 0.7f;
    return c;
}

/* ------------------------------------------------------------------ */
/* Exhaustive parity: SoL vs legacy vs FP64 ref, in-place vs out-of-place */
/* ------------------------------------------------------------------ */

struct HrCfgCase { const char* name; FditHighlightRecoveryConfig cfg; bool use_mask; };

static void run_parity(int W, int H, uint32_t seed, bool off_src, bool off_dst) {
    const size_t img_n   = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;
    const size_t img_bytes   = img_n * sizeof(float);
    const size_t plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n);
    fill_lcg(h_src.data(), img_n, seed);
    fill_lcg(h_mask.data(), plane_n, seed ^ 0x9E3779B9u);

    /* Sanitization specials: NaN / +-Inf / negative / >1 samples. */
    if (img_n >= 12) { h_src[3] = NAN; h_src[7] = INFINITY; h_src[10] = -2.0f; }
    if (img_n >= 31) { h_src[28] = -INFINITY; h_src[29] = 3e38f; h_src[30] = NAN; }
    /* Mask specials: zero gate, NaN gate, Inf gate, tiny positive gate. */
    if (plane_n >= 12) { h_mask[2] = 0.0f; h_mask[4] = NAN; h_mask[6] = INFINITY; h_mask[8] = -INFINITY; }

    float *src = nullptr, *dst_a = nullptr, *dst_b = nullptr, *dst_c = nullptr, *mask = nullptr;
    CU(cudaMalloc(&src,    (img_n + 4) * sizeof(float))); /* slack for +4B offsets */
    CU(cudaMalloc(&dst_a,  (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&dst_b,  (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&dst_c,  (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&mask,   plane_n * sizeof(float)));

    float* srcp   = src + (off_src ? 1 : 0);
    float* dstap  = dst_a + (off_dst ? 1 : 0);

    /* Upload through the ACTUAL (possibly +4B-offset) pointers the kernels see,
     * never through the raw allocation base. Every byte count carries sizeof(T). */
    CU(cudaMemcpy(srcp,  h_src.data(),  img_bytes,   cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask,  h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));

    std::vector<HrCfgCase> cases;
    cases.push_back({ "default_masked",   hr_base_cfg(),   true });
    cases.push_back({ "extreme_masked",   hr_extreme_cfg(), true });
    { FditHighlightRecoveryConfig c = hr_extreme_cfg(); c.is_linear = 1; cases.push_back({ "extreme_linear", c, true }); }
    cases.push_back({ "hue_masked",       hr_hue_cfg(),     true });
    cases.push_back({ "extreme_nomask",   hr_extreme_cfg(), false });

    double worst_ref = 0.0, worst_legacy = 0.0, worst_ab = 0.0;
    int viol_ref = 0, viol_legacy = 0, viol_ab = 0, viol_ip = 0, viol_ulp = 0;

    const double kPi = 3.14159265358979323846;

    for (const HrCfgCase& cc : cases) {
        const FditHighlightRecoveryConfig& cfg = cc.cfg;
        float* mkp = cc.use_mask ? mask : nullptr;

        /* Poison every destination with NaN bit patterns before each run. */
        CU(cudaMemset(dstap, 0xFF, img_bytes));
        CU(cudaMemset(dst_b, 0xFF, img_bytes));
        CU(cudaMemset(dst_c, 0xFF, img_bytes));

        /* SoL out-of-place (env unset). */
        unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");
        CHECK(fdit_highlight_recovery_apply_f32(srcp, dstap, mkp, W, H, &cfg, 0) == 0, "parity SoL launch");
        CU(cudaDeviceSynchronize());

        /* Legacy out-of-place (FDIT_HIGHLIGHT_RECOVERY_LEGACY=1). */
        setenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY", "1", 1);
        CHECK(fdit_highlight_recovery_apply_f32(srcp, dst_b, mkp, W, H, &cfg, 0) == 0, "parity legacy launch");
        CU(cudaDeviceSynchronize());
        unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");

        /* SoL in-place: preload a dedicated buffer with an exact copy of src,
         * then apply with dst == src (the SAME pointer => true in-place). */
        float* ip_buf = dst_c + (off_dst ? 1 : 0);
        CU(cudaMemset(ip_buf, 0xFF, img_bytes));
        CU(cudaMemcpyAsync(ip_buf, srcp, img_bytes, cudaMemcpyDeviceToDevice, 0));
        CU(cudaStreamSynchronize(0));
        CHECK(fdit_highlight_recovery_apply_f32(ip_buf, ip_buf, mkp, W, H, &cfg, 0) == 0, "parity in-place launch");
        CU(cudaDeviceSynchronize());

        std::vector<float> h_a(img_n), h_b(img_n), h_c(img_n);
        CU(cudaMemcpy(h_a.data(), dstap, img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_b.data(), dst_b,  img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_c.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));

        const double sh_rad = cfg.shadow_hue_deg * (kPi / 180.0);
        const double hl_rad = cfg.highlight_hue_deg * (kPi / 180.0);
        const double cs = std::cos(sh_rad), ss = std::sin(sh_rad);
        const double ch = std::cos(hl_rad), sh_ = std::sin(hl_rad);

        for (size_t p = 0; p < plane_n; ++p) {
            const float* spx = h_src.data() + p * 3;
            const float* apx = h_a.data() + p * 3;
            const float* bpx = h_b.data() + p * 3;
            const float* cpx = h_c.data() + p * 3;

            /* Effective mask gate mirrors the device sanitization (invert off here). */
            const bool gated_out = cc.use_mask && !(std::isfinite(h_mask[p]) && h_mask[p] > 0.0f);

            if (gated_out) {
                /* Strict 0-ULP: bitwise identity with the raw source bits in
                 * ALL three runs (SoL oop, legacy oop, SoL in-place). */
                for (int k = 0; k < 3; ++k) {
                    if (bits(spx[k]) != bits(apx[k])) ++viol_ulp;
                    if (bits(spx[k]) != bits(bpx[k])) ++viol_ulp;
                    if (bits(spx[k]) != bits(cpx[k])) ++viol_ulp;
                }
            } else {
                float exp_px[3];
                hr_ref_apply_pixel(spx, cc.use_mask ? &h_mask[p] : nullptr, exp_px, cfg, cs, ss, ch, sh_);
                for (int k = 0; k < 3; ++k) {
                    if (std::isnan(apx[k]) || std::isinf(apx[k])) { ++viol_ref; continue; }
                    if (std::isnan(bpx[k]) || std::isinf(bpx[k])) { ++viol_legacy; continue; }
                    const double da = std::fabs((double)apx[k] - (double)exp_px[k]);
                    const double db = std::fabs((double)bpx[k] - (double)exp_px[k]);
                    const double dab = std::fabs((double)apx[k] - (double)bpx[k]);
                    if (da > worst_ref) worst_ref = da;
                    if (db > worst_legacy) worst_legacy = db;
                    if (dab > worst_ab)   worst_ab   = dab;
                    if (da > 3e-5) ++viol_ref;
                    if (db > 3e-5) ++viol_legacy;
                    if (dab > 3e-5) ++viol_ab;
                    /* In-place must be BITWISE identical to out-of-place. */
                    if (bits(apx[k]) != bits(cpx[k])) ++viol_ip;
                }
            }
        }
    }

    CHECK(viol_ref == 0,    "parity vs FP64 reference (<= 3e-5)");
    CHECK(viol_legacy == 0, "parity vs legacy kernel (<= 3e-5)");
    CHECK(viol_ab == 0,     "SoL vs legacy diff (<= 3e-5)");
    CHECK(viol_ip == 0,     "in-place bitwise identical to out-of-place");
    CHECK(viol_ulp == 0,    "gated-out pixels strict 0-ULP bitwise");
    std::printf("INFO parity %dx%d off_src=%d off_dst=%d worst_ref=%.3g worst_legacy=%.3g worst_ab=%.3g\n",
                W, H, off_src ? 1 : 0, off_dst ? 1 : 0, worst_ref, worst_legacy, worst_ab);

    CU(cudaFree(src)); CU(cudaFree(dst_a)); CU(cudaFree(dst_b)); CU(cudaFree(dst_c));
    CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */
/* Env semantics: unset == "0" bitwise SoL; "1" selects legacy.        */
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

    const FditHighlightRecoveryConfig cfg = hr_extreme_cfg();

    unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY"); /* SoL path */
    CHECK(fdit_highlight_recovery_apply_f32(src, dst1, mask, W, H, &cfg, 0) == 0, "env: unset launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY", "0", 1); /* must also select SoL */
    CHECK(fdit_highlight_recovery_apply_f32(src, dst2, mask, W, H, &cfg, 0) == 0, "env: '0' launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY", "1", 1); /* legacy kernel */
    CHECK(fdit_highlight_recovery_apply_f32(src, dst3, mask, W, H, &cfg, 0) == 0, "env: '1' launch");
    CU(cudaDeviceSynchronize());
    unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");

    std::vector<float> h1(img_n), h2(img_n), h3(img_n);
    CU(cudaMemcpy(h1.data(), dst1, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h2.data(), dst2, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h3.data(), dst3, img_bytes, cudaMemcpyDeviceToHost));

    int mism = 0; double worst = 0.0;
    for (size_t i = 0; i < img_n; ++i) {
        if (bits(h1[i]) != bits(h2[i])) ++mism; /* unset == "0" bitwise */
        if (std::isnan(h3[i]) || std::isinf(h3[i])) { ++mism; continue; } /* legacy output finite */
        worst = std::max(worst, std::fabs((double)h1[i] - (double)h3[i]));
    }
    CHECK(mism == 0 && worst <= 3e-5, "env semantics: unset=='0' bitwise identical + legacy within 3e-5");
    std::printf("PASS env_semantics\n");

    CU(cudaFree(src)); CU(cudaFree(dst1)); CU(cudaFree(dst2)); CU(cudaFree(dst3)); CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */
/* Validation / ABI regression lock on BOTH paths.                     */
/* ------------------------------------------------------------------ */

static void test_rc_codes() {
    const int W = 8, H = 8; const size_t NP = (size_t)W * H;
    const size_t img_bytes = NP * 3 * sizeof(float);
    const size_t mask_bytes = NP * sizeof(float);

    float* d_src = nullptr; float* d_dst = nullptr; float* d_alias = nullptr;
    CU(cudaMalloc(&d_src, img_bytes)); CU(cudaMalloc(&d_dst, img_bytes));
    CU(cudaMalloc(&d_alias, 3 * img_bytes + mask_bytes + 64));

    const FditHighlightRecoveryConfig cfg = hr_base_cfg();

    for (int legacy = 0; legacy <= 1; ++legacy) {
        if (legacy) setenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY", "1", 1);
        else        unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");

        CHECK(fdit_highlight_recovery_apply_f32(nullptr, d_dst, nullptr, W, H, &cfg, 0) == -1, "-1 null src");
        CHECK(fdit_highlight_recovery_apply_f32(d_src, nullptr, nullptr, W, H, &cfg, 0) == -1, "-1 null dst");
        CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, nullptr, 0) == -1, "-1 null cfg");
        CHECK(fdit_highlight_recovery_apply_f32(reinterpret_cast<const float*>(reinterpret_cast<char*>(d_src) + 1),
                                                d_dst, nullptr, W, H, &cfg, 0) == -2, "-2 misaligned src");
        CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, reinterpret_cast<const float*>(reinterpret_cast<char*>(d_alias) + 2),
                                                W, H, &cfg, 0) == -2, "-2 misaligned mask");
        { FditHighlightRecoveryConfig bad = cfg; bad.highlight_compress = std::nanf("");
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 NaN compress"); }
        { FditHighlightRecoveryConfig bad = cfg; bad.reserved[1] = 7;
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 reserved!=0"); }
        { FditHighlightRecoveryConfig bad = cfg; bad.highlight_pivot = 0.99f;
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 pivot out of range"); }
        { FditHighlightRecoveryConfig bad = cfg; bad.rolloff_knee = 0.9f;
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 knee out of range"); }
        { FditHighlightRecoveryConfig bad = cfg; bad.shadow_lift = -0.8f;
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 lift out of range"); }
        { FditHighlightRecoveryConfig bad = cfg; bad.split_balance = 1.5f;
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 balance out of range"); }
        { FditHighlightRecoveryConfig bad = cfg; bad.opacity = -0.1f;
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 opacity out of range"); }
        { FditHighlightRecoveryConfig bad = cfg; bad.is_linear = 5;
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 is_linear!=0/1"); }
        { FditHighlightRecoveryConfig bad = cfg; bad.invert_mask = -1;
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, H, &bad, 0) == -2, "-2 invert_mask!=0/1"); }
        { /* partial overlap of distinct views of one allocation -> -2 */
          char* base = reinterpret_cast<char*>(d_alias);
          float* p_src = reinterpret_cast<float*>(base + 16);
          float* p_dst = p_src + NP * 3 - 1; /* overlaps the last pixel of src partially */
          CHECK(fdit_highlight_recovery_apply_f32(p_src, p_dst, nullptr, W, H, &cfg, 0) == -2, "partial overlap rejected"); }
        { /* mask view placed so its head partially overlaps the tail of src -> mask check fires first */
          char* base = reinterpret_cast<char*>(d_alias);
          float* p_src = reinterpret_cast<float*>(base + 16);
          float* p_dst = p_src + NP * 3 - 1;
          float* p_mask = reinterpret_cast<float*>(base + 16 + img_bytes - mask_bytes / 2);
          CHECK(fdit_highlight_recovery_apply_f32(p_src, p_dst, p_mask, W, H, &cfg, 0) == -2, "mask/src overlap rejected"); }
        { /* full-identity mask==src view must also be rejected (only src==dst identity allowed) */
          CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, d_src /* mask aliases src fully */, W, H, &cfg, 0) == -2,
                "mask==src identity rejected"); }
        { /* in-place dst==src must NOT be rejected as overlap */
          const int rc_ip = fdit_highlight_recovery_apply_f32(d_src, d_src /* in-place */, nullptr, W, H, &cfg, 0);
          CHECK(rc_ip == 0 || rc_ip == -3, "in-place allowed"); }

        CHECK(fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, 0 /* zero width */, H, &cfg, 0) == -2 &&
              fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, 0 /* zero height */, &cfg, 0) == -2 &&
              fdit_highlight_recovery_apply_f32(d_src, d_dst, nullptr, W, -1 /* negative height */, &cfg, 0) == -2,
              "zero/negative dims rejected");

        unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");
    }

    std::printf("PASS rc_codes\n");
    CU(cudaFree(d_src)); CU(cudaFree(d_dst)); CU(cudaFree(d_alias));
}

/* ------------------------------------------------------------------ */
/* Strict 0-ULP fast paths: opacity==0 / neutral config / mask gating  */
/* (NaN payloads / Inf / -0.0 bits), invert complement, NULL==ones,    */
/* and the guarded neutral/op0 D2D fast path -- oop AND in-place.      */
/* ------------------------------------------------------------------ */

static void test_ulp_bitwise() {
    const int W = 8, H = 4; /* 32 pixels */
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n);
    fill_lcg(h_src.data(), img_n, 55u);
    fill_lcg(h_mask.data(), plane_n, 56u);

    const FditHighlightRecoveryConfig cfg = hr_extreme_cfg();

    /* Mask gating specials: zero gate at px 1/3/5/7, NaN gate at px 9, +-Inf gates at px 11/13. */
    for (int px = 1; px < plane_n; px += 2) h_mask[px] = 0.0f;
    h_mask[9] = NAN; h_mask[11] = INFINITY; h_mask[13] = -INFINITY;
    /* Junk bits on every gated-out pixel: NaN payload / Inf / -0.0 must survive verbatim. */
    for (int px = 0; px < plane_n; ++px) {
        if (!(std::isfinite(h_mask[px]) && h_mask[px] > 0.0f)) {
            h_src[px * 3 + 0] = std::nanf("");
            h_src[px * 3 + 1] = INFINITY;
            h_src[px * 3 + 2] = -0.0f; /* negative zero bits must survive verbatim */
        }
    }

    float *src = nullptr, *dst_oop = nullptr, *dst_ip = nullptr, *mask = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_oop, img_bytes));
    CU(cudaMalloc(&dst_ip, img_bytes)); CU(cudaMalloc(&mask, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));

    /* Out-of-place: poison then apply; gated-out pixels bitwise, graded pixels changed+finite. */
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");
    CHECK(fdit_highlight_recovery_apply_f32(src, dst_oop, mask, W, H, &cfg, 0) == 0, "ulp oop launch");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_oop(img_n);
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));

    /* In-place: preload exact src copy into dst_ip, then apply with
     * dst == src (the SAME pointer => true in-place), same bitwise checks. */
    CU(cudaMemcpyAsync(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
    CU(cudaStreamSynchronize(0));
    CHECK(fdit_highlight_recovery_apply_f32(dst_ip, dst_ip, mask, W, H, &cfg, 0) == 0, "ulp ip launch");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip(img_n);
    CU(cudaMemcpy(h_ip.data(), dst_ip, img_bytes, cudaMemcpyDeviceToHost));

    int bad = 0, changed_ok = 0;
    for (int px = 0; px < plane_n; ++px) {
        const bool gated_out = !(std::isfinite(h_mask[px]) && h_mask[px] > 0.0f);
        for (int k = 0; k < 3; ++k) {
            if (gated_out) {
                if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++bad;
                if (bits(h_ip[px * 3 + k])  != bits(h_src[px * 3 + k])) ++bad;
            } else {
                if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++changed_ok; /* must differ */
                if (bits(h_ip[px * 3 + k])  != bits(h_src[px * 3 + k])) ++changed_ok;
                if (std::isnan(h_oop[px * 3 + k]) || std::isinf(h_oop[px * 3 + k])) ++bad; /* graded finite */
            }
        }
    }
    CHECK(bad == 0 && changed_ok > 0, "mask-gated pixels bitwise 0-ULP + graded pixels changed & finite");

    /* invert_mask=1 flips which pixels pass through untouched. */
    FditHighlightRecoveryConfig icfg = cfg; icfg.invert_mask = 1;
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_highlight_recovery_apply_f32(src, dst_oop, mask, W, H, &icfg, 0) == 0, "invert oop launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));
    int inv_bad = 0, inv_changed = 0;
    for (int px = 0; px < plane_n; ++px) {
        const float m_s = std::isfinite(h_mask[px]) ? std::min(std::max(h_mask[px], 0.0f), 1.0f) : 0.0f;
        const bool gated_out = (1.0f - m_s) <= 0.0f; /* invert: gate where mask==1 */
        for (int k = 0; k < 3; ++k) {
            if (gated_out) { if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++inv_bad; }
            else { if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++inv_changed; }
        }
    }
    CHECK(inv_bad == 0 && inv_changed > 0, "invert_mask gates complement correctly (bitwise)");

    /* opacity==0 and neutral config: EVERY pixel bitwise passthrough incl. junk bits. */
    std::vector<float> h_junk(img_n);
    const float junk[] = { std::nanf(""), INFINITY, -INFINITY, std::nanf("") };
    for (size_t i = 0; i < img_n; ++i) h_junk[i] = junk[i % 4];
    CU(cudaMemcpy(src, h_junk.data(), img_bytes, cudaMemcpyHostToDevice));

    FditHighlightRecoveryConfig zcfg = cfg; zcfg.opacity = 0.0f; /* extreme effects but opacity==0 */
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_highlight_recovery_apply_f32(src, dst_oop, nullptr, W, H, &zcfg, 0) == 0, "op0 launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));
    int z_bad = 0; for (size_t i = 0; i < img_n; ++i) if (bits(h_oop[i]) != bits(h_junk[i])) ++z_bad;
    CHECK(z_bad == 0, "opacity==0 -> exact 0-ULP bit copy via D2D fast path (uint32 compare)");

    FditHighlightRecoveryConfig ncfg = cfg; /* neutral config with opacity=1: all effect knobs idle */
    ncfg.highlight_compress = 0.0f; ncfg.shadow_lift = 0.0f; ncfg.shadow_sat = 0.0f; ncfg.highlight_sat = 0.0f;
    ncfg.split_balance = 0.5f;
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_highlight_recovery_apply_f32(src, dst_oop, nullptr, W, H, &ncfg, 0) == 0, "neutral launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));
    int n_bad = 0; for (size_t i = 0; i < img_n; ++i) if (bits(h_oop[i]) != bits(h_junk[i])) ++n_bad;
    CHECK(n_bad == 0, "neutral cfg -> exact 0-ULP bit copy via D2D fast path");

    /* In-place neutral/op0 identity: rc==0 and buffer untouched. */
    CU(cudaMemcpyAsync(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
    CU(cudaStreamSynchronize(0));
    CHECK(fdit_highlight_recovery_apply_f32(dst_ip, dst_ip, nullptr, W, H, &zcfg, 0) == 0, "op0 in-place identity launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_ip.data(), dst_ip, img_bytes, cudaMemcpyDeviceToHost));
    int ip_bad = 0; for (size_t i = 0; i < img_n; ++i) if (bits(h_ip[i]) != bits(h_junk[i])) ++ip_bad;
    CHECK(ip_bad == 0, "op0 in-place identity leaves bits untouched");

    /* NULL mask must equal all-ones mask bit-exactly on a NON-neutral config (kernel path). */
    std::vector<float> h_ones(plane_n, 1.0f);
    CU(cudaMemcpy(mask, h_ones.data(), plane_bytes, cudaMemcpyHostToDevice));
    std::vector<float> out_ones(img_n), out_null(img_n);
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_highlight_recovery_apply_f32(src, dst_oop, mask, W, H, &cfg, 0) == 0, "ones-mask launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(out_ones.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_highlight_recovery_apply_f32(src, dst_oop, nullptr, W, H, &cfg, 0) == 0, "null-mask launch");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(out_null.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));
    int nm = 0; for (size_t i = 0; i < img_n; ++i) if (bits(out_ones[i]) != bits(out_null[i])) ++nm;
    CHECK(nm == 0, "NULL mask == all-ones mask bit-exact");

    std::printf("PASS ulp_bitwise\n");
    CU(cudaFree(src)); CU(cudaFree(dst_oop)); CU(cudaFree(dst_ip)); CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */
/* CUDA Graph capture + 5 NaN-poisoned replays bit-identical to eager  */
/* (out-of-place, in-place, and the captured D2D fast-path memcpy).    */
/* ------------------------------------------------------------------ */

static void test_graph() {
    const int W = 32, H = 24; /* 768 px: full quads, no tail */
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n);
    fill_lcg(h_src.data(), img_n, 71u);
    fill_lcg(h_mask.data(), plane_n, 72u);
    for (size_t p = 4; p < plane_n; p += 9u) h_mask[p] = 0.0f; /* guaranteed gated-out pixels */

    float *src = nullptr, *dst_e = nullptr, *dst_g = nullptr, *ip_buf = nullptr, *mask = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_e, img_bytes));
    CU(cudaMalloc(&dst_g, img_bytes)); CU(cudaMalloc(&ip_buf, img_bytes));
    CU(cudaMalloc(&mask, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));

    const FditHighlightRecoveryConfig cfg = hr_extreme_cfg();
    unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");

    /* ---- (1) Out-of-place: eager reference bits. ---- */
    CHECK(fdit_highlight_recovery_apply_f32(src, dst_e, mask, W, H, &cfg, 0) == 0, "graph eager oop");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ref(img_n);
    CU(cudaMemcpy(h_ref.data(), dst_e, img_bytes, cudaMemcpyDeviceToHost));

    /* Poison BEFORE capture. */
    CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap = fdit_highlight_recovery_apply_f32(src, dst_g, mask, W, H, &cfg, stream);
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

    /* ---- (2) In-place under capture. ---- */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));
    /* Eager in-place reference (dst == src: the SAME pointer). */
    CHECK(fdit_highlight_recovery_apply_f32(ip_buf, ip_buf, mask, W, H, &cfg, 0) == 0, "graph eager ip");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip_ref(img_n);
    CU(cudaMemcpy(h_ip_ref.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));

    /* Restore ip_buf to the pristine src copy before capture. */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));

    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_ip = fdit_highlight_recovery_apply_f32(ip_buf, ip_buf, mask, W, H, &cfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap_ip == 0 && graph != nullptr, "graph capture ip rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int r = 1; r <= 5; ++r) {
        /* Restore pristine input per replay (ip buffer doubles as input). */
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

    /* ---- (3) D2D fast path captured as a memcpy node. ---- */
    FditHighlightRecoveryConfig ncfg = cfg; /* neutral config + null mask -> captured memcpy */
    ncfg.highlight_compress = 0.0f; ncfg.shadow_lift = 0.0f; ncfg.shadow_sat = 0.0f; ncfg.highlight_sat = 0.0f;
    CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_d2d = fdit_highlight_recovery_apply_f32(src, dst_g, nullptr, W, H, &ncfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap_d2d == 0 && graph != nullptr, "graph capture D2D fast path rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int r = 1; r <= 5; ++r) {
        CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream)); /* poison between replays */
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(h_rep.data(), dst_g, img_bytes, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i) {
            if (bits(h_rep[i]) != bits(h_src[i])) ++mism; /* verbatim bit copy of src */
        }
        CHECK(mism == 0, "graph D2D fast-path replay bitwise identical to src (poisoned)");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    std::printf("PASS graph\n");
    CU(cudaStreamDestroy(stream));
    CU(cudaFree(src)); CU(cudaFree(dst_e)); CU(cudaFree(dst_g)); CU(cudaFree(ip_buf));
    CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */
/* Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B.          */
/* ------------------------------------------------------------------ */

static void test_zero_leak() {
    const int W = 128, H = 96;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_mask(plane_n);
    fill_lcg(h_src.data(), img_n, 81u);
    fill_lcg(h_mask.data(), plane_n, 82u);

    float *src = nullptr, *dst = nullptr, *mask = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes)); CU(cudaMalloc(&mask, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));

    const FditHighlightRecoveryConfig cfg = hr_extreme_cfg();

    /* Warm-up cycles first (lazy context settling) for BOTH paths. */
    unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_highlight_recovery_apply_f32(src, dst, mask, W, H, &cfg, 0) == 0, "leak warmup SoL");
    }
    setenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY", "1", 1);
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_highlight_recovery_apply_f32(src, dst, mask, W, H, &cfg, 0) == 0, "leak warmup legacy");
    }
    unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");
    CU(cudaDeviceSynchronize());

    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_before = 0, total = 0;
        CU(cudaMemGetInfo(&free_before, &total));
        for (int i = 0; i < 13; ++i) { /* SoL */
            CHECK(fdit_highlight_recovery_apply_f32(src, dst, mask, W, H, &cfg, 0) == 0, "leak cycle SoL");
        }
        setenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY", "1", 1);
        for (int i = 0; i < 12; ++i) { /* legacy */
            CHECK(fdit_highlight_recovery_apply_f32(src, dst, mask, W, H, &cfg, 0) == 0, "leak cycle legacy");
        }
        unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");
        CU(cudaDeviceSynchronize());
        size_t free_after = 0;
        CU(cudaMemGetInfo(&free_after, &total));
        CHECK(free_after == free_before, "zero-leak: memGetInfo delta == 0");
        std::printf("INFO zero_leak cycle %d delta=%lld\n", cycle,
                    (long long)((long long)free_after - (long long)free_before));
    }

    std::printf("PASS zero_leak\n");
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */
/* Interleaved ABBA 26MP benchmark: SoL vs legacy across 4 configs.   */
/* ------------------------------------------------------------------ */

static float median_of(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static float time_one(float* src, const float* h_restore, bool restore_src,
                      float* mask, float* dst, int W, int H,
                      const FditHighlightRecoveryConfig& cfg, bool legacy) {
    if (restore_src) { /* reset in-place state OUTSIDE the timed region */
        const size_t img_bytes = (size_t)W * H * 3 * sizeof(float);
        CU(cudaMemcpyAsync(src, h_restore, img_bytes, cudaMemcpyHostToDevice, 0));
        CU(cudaStreamSynchronize(0));
    }
    if (legacy) setenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY", "1", 1);
    else        unsetenv("FDIT_HIGHLIGHT_RECOVERY_LEGACY");

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
    CU(cudaEventRecord(t0, 0));
    const int rc = fdit_highlight_recovery_apply_f32(src, dst, mask, W, H, &cfg, 0);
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

    std::vector<float> h_src(img_n), h_mask(plane_n);
    fill_lcg(h_src.data(), img_n, 2026u);
    fill_lcg(h_mask.data(), plane_n, 2027u);
    for (size_t p = 5; p < plane_n; p += 7u) h_mask[p] = 0.0f; /* guaranteed gated-out pixels */

    float *src = nullptr, *dst = nullptr, *mask = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes)); CU(cudaMalloc(&mask, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));

    struct BenchCase { const char* name; FditHighlightRecoveryConfig cfg; bool use_mask; bool inplace; };
    std::vector<BenchCase> cases;
    cases.push_back({ "a_default_masked_srgb",   hr_base_cfg(),   true, false });
    cases.push_back({ "b_default_nomask_srgb",   hr_base_cfg(),   false, false });
    { FditHighlightRecoveryConfig c = hr_extreme_cfg(); c.is_linear = 1; cases.push_back({ "c_extreme_linear_inplace", c, true, true }); }
    cases.push_back({ "d_hue_masked_srgb",       hr_hue_cfg(),     true, false });

    const int ROUNDS = 5;
    for (const BenchCase& bc : cases) {
        float* mkp = bc.use_mask ? mask : nullptr;
        float* dp  = bc.inplace ? src : dst;

        std::vector<float> sol_samples, leg_samples;
        sol_samples.reserve(ROUNDS * 2); leg_samples.reserve(ROUNDS * 2);
        for (int r = 0; r < ROUNDS; ++r) {
            /* Interleaved ABBA ordering cancels drift/thermal bias. */
            sol_samples.push_back(time_one(src, h_src.data(), bc.inplace, mkp, dp, W, H, bc.cfg, false));
            leg_samples.push_back(time_one(src, h_src.data(), bc.inplace, mkp, dp, W, H, bc.cfg, true));
            leg_samples.push_back(time_one(src, h_src.data(), bc.inplace, mkp, dp, W, H, bc.cfg, true));
            sol_samples.push_back(time_one(src, h_src.data(), bc.inplace, mkp, dp, W, H, bc.cfg, false));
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
        CHECK(sol_ms <= leg_ms * 2.0f, "bench26mp SoL not a regression vs legacy");
    }

    std::printf("PASS bench_26mp\n");
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */

int main() {
    test_env_semantics();
    test_rc_codes();
    test_ulp_bitwise();

    const int shapes[][2] = { { 1, 1 }, { 3, 2 }, { 7, 5 }, { 33, 19 }, { 127, 129 }, { 512, 384 } };
    uint32_t seed = 1000u;
    for (const auto& sh : shapes) {
        run_parity(sh[0], sh[1], seed++, false, false);
    }
    /* +4B-offset pointer variants (still 4B-aligned => validation-legal). */
    run_parity(33, 19, seed++, true, false);   /* offset src */
    run_parity(33, 19, seed++, false, true);   /* offset dst */
    run_parity(7, 5,  seed++, true, true);     /* both offset */

    test_graph();
    test_zero_leak();
    test_bench_26mp();

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
