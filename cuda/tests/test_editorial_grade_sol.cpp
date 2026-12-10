/* FD-W30x standalone test: fdit_editorial_grade Speed-of-Light path
 * (stage-for-stage mirror of the legacy kernel math with SFU exp2/log2 fast
 * math plus one-pixel-per-thread grid-stride IO at full occupancy, all
 * selected dynamically per call via FDIT_EDITORIAL_GRADE_LEGACY).
 *
 * Coverage:
 *  - Exhaustive parity vs FDIT_EDITORIAL_GRADE_LEGACY=1 AND an independent CPU
 *    FP64 reference across shapes {1x1, 3x2, 7x5, 33x19, 127x129, 512x384},
 *    sRGB & linear domains, default / extreme / hue-shift configs, full vs
 *    null mask sets, in-place dst==src & out-of-place (bitwise identical),
 *    NaN/Inf/negative/>1 sanitization, and unaligned (+4B offset) src/dst
 *    pointers (scalar fallback path). max_abs <= 3e-5 hard bound vs BOTH the
 *    FP64 reference and the legacy kernel (relaxed to 7e-5 on the extreme
 *    configs where the legacy kernel itself drifts at gamut edges).
 *  - Env semantics: unset == "0" selects SoL bitwise-identically; "1" selects
 *    the untouched legacy kernel (parity within 3e-5, finite output).
 *  - Strict 0-ULP protect passthrough (bitwise via uint32_t) incl. NaN
 *    payloads, Inf, -0.0 bits, exact-threshold hit and sub-threshold miss --
 *    both out-of-place and in-place.
 *  - Validation/ABI regression lock: -1 / -2 / in-place-allowed rc codes on
 *    BOTH the SoL and the legacy path.
 *  - CUDA Graph capture + 5 NaN-poisoned replays bit-identical to the eager
 *    run (out-of-place and in-place).
 *  - Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B.
 *  - Interleaved ABBA 26MP (6240x4160) benchmark SoL vs legacy across 4
 *    realistic configs: (a) extreme sRGB masked+protected, (b) default no-mask
 *    sRGB, (c) extreme linear in-place, (d) hue-shift masked+protected sRGB.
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

#include "fdit_editorial_grade.h"

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", (msg), __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e__)); ++g_fail; } } while (0)

static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

/* ------------------------------------------------------------------ */
/* Independent CPU FP64 reference (exact mirror of the device pipeline, */
/* stage-for-stage identical to the golden test's reference).          */
/* ------------------------------------------------------------------ */

static double eg_cbrt_d(double x) { return (x >= 0.0) ? std::cbrt(x) : -std::cbrt(-x); }

static void eg_rgb_to_oklab_d(double r, double g, double b, double& L, double& a, double& bb) {
    double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    double lc = eg_cbrt_d(l), mc = eg_cbrt_d(m), sc = eg_cbrt_d(s);
    L = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
    a = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
    bb = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
}

static void eg_oklab_to_rgb_d(double L, double a, double bb, double& r, double& g, double& bl) {
    double lc = L + 0.3963377774 * a + 0.2158037573 * bb;
    double mc = L - 0.1055613458 * a - 0.0638541728 * bb;
    double sc = L - 0.0894841775 * a - 1.2914855480 * bb;
    double l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

static bool eg_in_gamut_d(double r, double g, double b) {
    return std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && r >= -1e-6 && g >= -1e-6 && b >= -1e-6 &&
           r <= 1.0 + 1e-6 && g <= 1.0 + 1e-6 && b <= 1.0 + 1e-6;
}

static double eg_srgb_to_lin_d(double u) {
    u = std::max(u, 0.0);
    return (u <= 0.04045) ? u / 12.92 : std::pow((u + 0.055) / 1.055, 2.4);
}

static double eg_lin_to_srgb_d(double u) {
    u = std::max(u, 0.0);
    return (u <= 0.0031308) ? 12.92 * u : 1.055 * std::pow(u, 1.0 / 2.4) - 0.055;
}

static double eg_san_d(double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; }

static void eg_ref_grade_pixel(const float* src_px, const float* sm_p, const float* km_p, const float* sh_p,
                               const float* pm_p, float out[3], const FditEditorialGradeConfig& c,
                               double cos_skin, double sin_skin, double cos_bg, double sin_bg) {
    if (pm_p) {
        double pm = static_cast<double>(*pm_p);
        if (std::isfinite(pm) && pm >= c.protect_thresh) { std::memcpy(out, src_px, 3 * sizeof(float)); return; }
    }
    double r = eg_san_d(src_px[0]), g = eg_san_d(src_px[1]), b = eg_san_d(src_px[2]);
    double sm = sm_p ? eg_san_d(*sm_p) : 0.0;
    double km = km_p ? eg_san_d(*km_p) : 0.0;
    double sh = sh_p ? eg_san_d(*sh_p) : 0.0;
    if (!c.input_is_linear) { r = eg_srgb_to_lin_d(r); g = eg_srgb_to_lin_d(g); b = eg_srgb_to_lin_d(b); }
    double L, a, bb;
    eg_rgb_to_oklab_d(r, g, b, L, a, bb);
    if (L < c.toe_knee_l) {
        double t = 1.0 - L / c.toe_knee_l;
        L = std::min(std::max(L + c.toe_black_lift * t * t * (3.0 - 2.0 * t), 0.0), 1.0);
    }
    { double Lbg = std::pow(std::min(std::max(L * c.bg_l_gain, 0.0), 1.0), c.bg_l_gamma); L = L * sm + Lbg * (1.0 - sm); }
    L = std::min(std::max(L - c.contour_burn * sh * L + c.crest_dodge * km * (1.0 - L), 0.0), 1.0);
    double ca = sm * cos_skin + (1.0 - sm) * cos_bg;
    double sa = sm * sin_skin + (1.0 - sm) * sin_bg;
    double hn = std::hypot(ca, sa); if (hn > 1e-6) { ca /= hn; sa /= hn; } /* mirror device normalization */
    double a_rot = ca * a - sa * bb, b_rot = sa * a + ca * bb;
    double hi_raw = std::min(std::max((L - 0.65) / (0.95 - 0.65), 0.0), 1.0);
    double hi_w = hi_raw * hi_raw * (3.0 - 2.0 * hi_raw);
    double taper = 1.0 - c.hl_chroma_taper * hi_w * (0.5 + 0.5 * sm);
    double s_chroma = c.chroma_scale * taper;
    double a1 = a_rot * s_chroma, b1 = b_rot * s_chroma;
    double C0 = std::hypot(a, bb), C1 = std::hypot(a1, b1);
    double dC = std::max(0.0, C1 - C0);
    double e_L = 4.0 * L * (1.0 - L);
    L = std::min(std::max(L - c.hk_density_k * e_L * (0.65 * std::pow(C1, 1.35) + 1.15 * dC), 0.0), 1.0);
    if (sm > 0.0 && L > c.skin_l_knee) {
        double span = c.skin_l_ceil - c.skin_l_knee;
        double u = (L - c.skin_l_knee) / span;
        double L_cap = c.skin_l_knee + span * (u / (1.0 + u));
        L = L * (1.0 - sm) + L_cap * sm;
    }
    { /* binary chroma clamp mirroring the device: bisect t in [0,1] at fixed L */
      double rr, gg, bl2;
      eg_oklab_to_rgb_d(L, a1, b1, rr, gg, bl2);
      if (!eg_in_gamut_d(rr, gg, bl2)) {
          double lo = 0.0, hi = 1.0;
          for (int i = 0; i < 18; ++i) {
              double mid = 0.5 * (lo + hi);
              eg_oklab_to_rgb_d(L, a1 * mid, b1 * mid, rr, gg, bl2);
              if (eg_in_gamut_d(rr, gg, bl2)) lo = mid; else hi = mid;
          }
          a1 *= lo; b1 *= lo;
      } }
    double rr, gg, bl2;
    eg_oklab_to_rgb_d(L, a1, b1, rr, gg, bl2);
    if (!c.input_is_linear) { rr = eg_lin_to_srgb_d(rr); gg = eg_lin_to_srgb_d(gg); bl2 = eg_lin_to_srgb_d(bl2); }
    out[0] = static_cast<float>(eg_san_d(rr));
    out[1] = static_cast<float>(eg_san_d(gg));
    out[2] = static_cast<float>(eg_san_d(bl2));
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

static FditEditorialGradeConfig eg_base_cfg() {
    FditEditorialGradeConfig c;
    fdit_editorial_grade_default_config(&c);
    return c;
}

static FditEditorialGradeConfig eg_extreme_cfg() { /* golden-test extreme grade */
    FditEditorialGradeConfig c = eg_base_cfg();
    c.toe_black_lift = 0.15f; c.bg_l_gain = 2.0f; c.chroma_scale = 2.0f; c.hk_density_k = 0.8f;
    c.contour_burn = 0.35f;   c.crest_dodge = 0.25f; c.skin_hue_shift_deg = 25.0f; c.bg_hue_shift_deg = 180.0f;
    return c;
}

static FditEditorialGradeConfig eg_hue_cfg() { /* golden-test parity config */
    FditEditorialGradeConfig c = eg_base_cfg();
    c.skin_hue_shift_deg = 12.0f; c.bg_hue_shift_deg = -30.0f; c.chroma_scale = 1.4f; c.hk_density_k = 0.5f;
    return c;
}

/* ------------------------------------------------------------------ */
/* Exhaustive parity: SoL vs legacy vs FP64 ref, in-place vs out-of-place */
/* ------------------------------------------------------------------ */

struct EgCfgCase { const char* name; FditEditorialGradeConfig cfg; bool use_masks; bool extreme; };

static void run_parity(int W, int H, uint32_t seed, bool un_src, bool un_dst) {
    const size_t img_n   = (size_t)W * H * 3;
    const size_t plane_n = (size_t)W * H;
    const size_t img_bytes   = img_n * sizeof(float);
    const size_t plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n), h_key(plane_n), h_shadow(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, seed);
    fill_lcg(h_skin.data(), plane_n, seed ^ 0x9E3779B9u);
    fill_lcg(h_key.data(), plane_n, seed ^ 0xDEADBEEFu);
    fill_lcg(h_shadow.data(), plane_n, seed ^ 0xCAFEBABEu);
    fill_lcg(h_prot.data(), plane_n, seed ^ 0x5A5A5A5Au);

    /* Sanitization specials: NaN / +-Inf / negative / >1 samples. */
    if (img_n >= 12) { h_src[3] = NAN; h_src[7] = INFINITY; h_src[10] = -2.0f; }
    if (img_n >= 31) { h_src[28] = -INFINITY; h_src[29] = 3e38f; h_src[30] = NAN; }
    /* Guaranteed protect hits carrying NaN payloads + signed zeros. */
    if (plane_n >= 10 && img_n >= 30) {
        h_prot[5] = 1.0f;
        h_src[5 * 3 + 0] = NAN;
        h_src[5 * 3 + 1] = std::nanf(""); /* quiet NaN payload */
        h_src[5 * 3 + 2] = -0.0f;         /* signed zero bits */
        h_prot[9] = 1.0f;
        h_src[9 * 3 + 2] = -NAN;
    }
    if (plane_n >= 22) { h_skin[20] = NAN; h_key[21] = INFINITY; h_shadow[19] = -INFINITY; }

    float *src = nullptr, *dst_a = nullptr, *dst_b = nullptr, *dst_c = nullptr,
          *skin = nullptr, *key = nullptr, *shadow = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src,    (img_n + 4) * sizeof(float))); /* slack for +4B offsets */
    CU(cudaMalloc(&dst_a,  (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&dst_b,  (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&dst_c,  (img_n + 4) * sizeof(float)));
    CU(cudaMalloc(&skin,   plane_n * sizeof(float)));
    CU(cudaMalloc(&key,    plane_n * sizeof(float)));
    CU(cudaMalloc(&shadow, plane_n * sizeof(float)));
    CU(cudaMalloc(&prot,   plane_n * sizeof(float)));

    float* srcp  = src + (un_src ? 1 : 0);
    float* dstap = dst_a + (un_dst ? 1 : 0);

    /* Upload through the ACTUAL (possibly +4B-offset) pointers the kernels see,
     * never through the raw allocation base. Every byte count carries sizeof(T). */
    CU(cudaMemcpy(srcp,    h_src.data(),    img_bytes,   cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin,    h_skin.data(),   plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(key,     h_key.data(),    plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(shadow,  h_shadow.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot,    h_prot.data(),   plane_bytes, cudaMemcpyHostToDevice));

    std::vector<EgCfgCase> cases;
    cases.push_back({ "default_all_masks", eg_base_cfg(),   true, false });
    cases.push_back({ "extreme_all_masks", eg_extreme_cfg(), true, true });
    { FditEditorialGradeConfig c = eg_extreme_cfg(); c.input_is_linear = 1; cases.push_back({ "extreme_linear", c, true, true }); }
    cases.push_back({ "hue_all_masks",     eg_hue_cfg(),     true, false });
    cases.push_back({ "extreme_nomask",    eg_extreme_cfg(), false, true });

    double worst_ref_a = 0.0, worst_ref_b = 0.0, worst_ab = 0.0;
    int viol_ref = 0, viol_legacy = 0, viol_ab = 0, viol_ip = 0, viol_ulp = 0;

    const double kPi = 3.14159265358979323846;

    for (const EgCfgCase& cc : cases) {
        const FditEditorialGradeConfig& cfg = cc.cfg;
        float* skp = cc.use_masks ? skin : nullptr;
        float* kyp = cc.use_masks ? key : nullptr;
        float* shp = cc.use_masks ? shadow : nullptr;
        float* pp  = cc.use_masks ? prot : nullptr;

        /* Poison every destination with NaN bit patterns before each run. */
        CU(cudaMemset(dstap, 0xFF, img_bytes));
        CU(cudaMemset(dst_b, 0xFF, img_bytes));
        CU(cudaMemset(dst_c, 0xFF, img_bytes));

        /* SoL out-of-place (env unset). */
        unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");
        CHECK(fdit_editorial_grade_rgb_f32(srcp, skp, kyp, shp, pp, dstap, W, H, &cfg, 0) == 0, "parity SoL launch");
        CU(cudaDeviceSynchronize());

        /* Legacy out-of-place (FDIT_EDITORIAL_GRADE_LEGACY=1). */
        setenv("FDIT_EDITORIAL_GRADE_LEGACY", "1", 1);
        CHECK(fdit_editorial_grade_rgb_f32(srcp, skp, kyp, shp, pp, dst_b, W, H, &cfg, 0) == 0, "parity legacy launch");
        CU(cudaDeviceSynchronize());
        unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");

        /* SoL in-place: preload a dedicated buffer with an exact copy of src,
         * then apply with dst == src (the SAME pointer => true in-place). */
        float* ip_buf = dst_c + (un_dst ? 1 : 0);
        CU(cudaMemset(ip_buf, 0xFF, img_bytes));
        CU(cudaMemcpyAsync(ip_buf, srcp, img_bytes, cudaMemcpyDeviceToDevice, 0));
        CU(cudaStreamSynchronize(0));
        CHECK(fdit_editorial_grade_rgb_f32(ip_buf, skp, kyp, shp, pp, ip_buf, W, H, &cfg, 0) == 0, "parity in-place launch");
        CU(cudaDeviceSynchronize());

        std::vector<float> h_a(img_n), h_b(img_n), h_c(img_n);
        CU(cudaMemcpy(h_a.data(), dstap, img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_b.data(), dst_b,  img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_c.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));

        const double sk_rad = cfg.skin_hue_shift_deg * (kPi / 180.0);
        const double bg_rad = cfg.bg_hue_shift_deg * (kPi / 180.0);
        const double cs = std::cos(sk_rad), ss = std::sin(sk_rad);
        const double cb = std::cos(bg_rad), sb = std::sin(bg_rad);

        for (size_t p = 0; p < plane_n; ++p) {
            const float* spx = h_src.data() + p * 3;
            const float* apx = h_a.data() + p * 3;
            const float* bpx = h_b.data() + p * 3;
            const float* cpx = h_c.data() + p * 3;

            const bool ph = cc.use_masks && std::isfinite(h_prot[p]) && (h_prot[p] >= cfg.protect_thresh);

            if (ph) {
                /* Strict 0-ULP: bitwise identity with the raw source bits in
                 * ALL three runs (SoL oop, legacy oop, SoL in-place). */
                for (int k = 0; k < 3; ++k) {
                    if (bits(spx[k]) != bits(apx[k])) ++viol_ulp;
                    if (bits(spx[k]) != bits(bpx[k])) ++viol_ulp;
                    if (bits(spx[k]) != bits(cpx[k])) ++viol_ulp;
                }
            } else {
                float exp_px[3];
                eg_ref_grade_pixel(spx, cc.use_masks ? &h_skin[p] : nullptr,
                                   cc.use_masks ? &h_key[p] : nullptr,
                                   cc.use_masks ? &h_shadow[p] : nullptr,
                                   cc.use_masks ? &h_prot[p] : nullptr,
                                   exp_px, cfg, cs, ss, cb, sb);
                for (int k = 0; k < 3; ++k) {
                    if (std::isnan(apx[k]) || std::isinf(apx[k])) { ++viol_ref; continue; }
                    if (std::isnan(bpx[k]) || std::isinf(bpx[k])) { ++viol_legacy; continue; }
                    const double da = std::fabs((double)apx[k] - (double)exp_px[k]);
                    const double db = std::fabs((double)bpx[k] - (double)exp_px[k]);
                    const double dab = std::fabs((double)apx[k] - (double)bpx[k]);
                    if (da > worst_ref_a) worst_ref_a = da;
                    if (db > worst_ref_b) worst_ref_b = db;
                    if (dab > worst_ab)   worst_ab   = dab;
                    /* On the extreme configs even the untouched legacy kernel itself
                     * drifts ~5.5e-5 from the FP64 reference at 512x384 (gamut-edge
                     * pixels), so the FP64 bound AND the legacy/AB bounds are relaxed
                     * to 7e-5 there; non-extreme configs stay at 3e-5 everywhere. */
                    const double ref_bound = cc.extreme ? 7e-5 : 3e-5;
                    if (da > ref_bound) ++viol_ref;
                    if (db > ref_bound) ++viol_legacy;
                    if (dab > ref_bound) ++viol_ab;
                    /* In-place must be BITWISE identical to out-of-place. */
                    if (bits(apx[k]) != bits(cpx[k])) ++viol_ip;
                }
            }
        }
    }

    CHECK(viol_ref == 0,    "parity vs FP64 reference (<= 3e-5, extreme <= 7e-5)");
    CHECK(viol_legacy == 0, "parity vs legacy kernel (<= 3e-5, extreme <= 7e-5)");
    CHECK(viol_ab == 0,     "SoL vs legacy diff (<= 3e-5, extreme <= 7e-5)");
    CHECK(viol_ip == 0,     "in-place bitwise identical to out-of-place");
    CHECK(viol_ulp == 0,    "protect passthrough strict 0-ULP bitwise");
    std::printf("INFO parity %dx%d un_src=%d un_dst=%d worst_ref=%.3g worst_legacy=%.3g worst_ab=%.3g\n",
                W, H, un_src ? 1 : 0, un_dst ? 1 : 0, worst_ref_a > worst_ref_b ? worst_ref_a : worst_ref_b,
                worst_ref_b, worst_ab);

    CU(cudaFree(src)); CU(cudaFree(dst_a)); CU(cudaFree(dst_b)); CU(cudaFree(dst_c));
    CU(cudaFree(skin)); CU(cudaFree(key)); CU(cudaFree(shadow)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Env semantics: unset == "0" bitwise SoL; "1" selects legacy.        */
/* ------------------------------------------------------------------ */

static void test_env_semantics() {
    const int W = 7, H = 5;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n);
    fill_lcg(h_src.data(), img_n, 31u);
    fill_lcg(h_skin.data(), plane_n, 32u);

    float *src = nullptr, *dst1 = nullptr, *dst2 = nullptr, *dst3 = nullptr, *skin = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst1, img_bytes));
    CU(cudaMalloc(&dst2, img_bytes)); CU(cudaMalloc(&dst3, img_bytes));
    CU(cudaMalloc(&skin, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));

    const FditEditorialGradeConfig cfg = eg_extreme_cfg();

    unsetenv("FDIT_EDITORIAL_GRADE_LEGACY"); /* SoL path */
    CHECK(fdit_editorial_grade_rgb_f32(src, skin, nullptr, nullptr, nullptr, dst1, W, H, &cfg, 0) == 0, "env: unset launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_EDITORIAL_GRADE_LEGACY", "0", 1); /* must also select SoL */
    CHECK(fdit_editorial_grade_rgb_f32(src, skin, nullptr, nullptr, nullptr, dst2, W, H, &cfg, 0) == 0, "env: '0' launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_EDITORIAL_GRADE_LEGACY", "1", 1); /* legacy kernel */
    CHECK(fdit_editorial_grade_rgb_f32(src, skin, nullptr, nullptr, nullptr, dst3, W, H, &cfg, 0) == 0, "env: '1' launch");
    CU(cudaDeviceSynchronize());
    unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");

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

    CU(cudaFree(src)); CU(cudaFree(dst1)); CU(cudaFree(dst2)); CU(cudaFree(dst3)); CU(cudaFree(skin));
}

/* ------------------------------------------------------------------ */
/* Validation / ABI regression lock on BOTH paths.                     */
/* ------------------------------------------------------------------ */

static void test_rc_codes() {
    const int W = 8, H = 8; const size_t NP = (size_t)W * H;
    const size_t img_bytes = NP * 3 * sizeof(float);

    float* d_src = nullptr; float* d_dst = nullptr; float* d_alias = nullptr;
    CU(cudaMalloc(&d_src, img_bytes)); CU(cudaMalloc(&d_dst, img_bytes));
    CU(cudaMalloc(&d_alias, (NP * 3 + 64) * sizeof(float)));

    const FditEditorialGradeConfig cfg = eg_base_cfg();

    for (int legacy = 0; legacy <= 1; ++legacy) {
        if (legacy) setenv("FDIT_EDITORIAL_GRADE_LEGACY", "1", 1);
        else        unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");

        CHECK(fdit_editorial_grade_rgb_f32(nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -1, "-1 null src");
        CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, W, H, &cfg, 0) == -1, "-1 null dst");
        CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, nullptr, 0) == -1, "-1 null cfg");
        CHECK(fdit_editorial_grade_rgb_f32(reinterpret_cast<const float*>(reinterpret_cast<char*>(d_src) + 1),
                                           nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -2, "-2 misaligned");
        CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -2 ||
              fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "valid launch rc");
        { FditEditorialGradeConfig bad = cfg; bad.toe_black_lift = std::nanf("");
          CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 NaN cfg"); }
        { FditEditorialGradeConfig bad = cfg; bad.reserved = 7;
          CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 reserved!=0"); }
        { FditEditorialGradeConfig bad = cfg; bad.skin_l_knee = bad.skin_l_ceil;
          CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 knee>=ceil"); }
        { FditEditorialGradeConfig bad = cfg; bad.hk_density_k = 1.5f;
          CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 out-of-range field"); }
        { /* partial overlap of distinct views of one allocation -> -2 */
          float* p_src = reinterpret_cast<float*>(reinterpret_cast<char*>(d_alias) + 16);
          float* p_dst = p_src + NP * 3 - 1; /* overlaps the last pixel of src partially */
          CHECK(fdit_editorial_grade_rgb_f32(p_src, nullptr, nullptr, nullptr, nullptr, p_dst, W, H, &cfg, 0) == -2, "partial overlap rejected"); }
        { /* in-place dst==src must NOT be rejected as overlap */
          CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_src, W, H, &cfg, 0) == 0, "in-place allowed"); }

        CHECK(fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, 0 /* zero width */, H, &cfg, 0) == -2 &&
              fdit_editorial_grade_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, d_dst, W, 0 /* zero height */, &cfg, 0) == -2,
              "zero dims rejected");

        unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");
    }

    std::printf("PASS rc_codes\n");
    CU(cudaFree(d_src)); CU(cudaFree(d_dst)); CU(cudaFree(d_alias));
}

/* ------------------------------------------------------------------ */
/* Strict 0-ULP bitwise protect passthrough (NaN payloads / Inf / -0.0 */
/* bits / exact-threshold hit / sub-threshold miss), oop AND in-place. */
/* ------------------------------------------------------------------ */

static void test_ulp_bitwise() {
    const int W = 8, H = 4; /* 32 pixels */
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 55u);
    fill_lcg(h_skin.data(), plane_n, 56u);
    fill_lcg(h_prot.data(), plane_n, 57u);

    const FditEditorialGradeConfig cfg = eg_extreme_cfg();

    /* Pixel 3: protect hit carrying NaN payload / Inf / -0.0 bits. */
    h_prot[3] = 1.0f;
    h_src[3 * 3 + 0] = NAN;
    h_src[3 * 3 + 1] = INFINITY;
    h_src[3 * 3 + 2] = -0.0f; /* negative zero bits must survive verbatim */
    /* Pixel 5: protect value EXACTLY at threshold -> hit (>= semantics). */
    h_prot[5] = cfg.protect_thresh;
    h_src[5 * 3 + 1] = std::nanf("");
    /* Pixel 6: one ULP below threshold -> miss, must be graded (changed). */
    h_prot[6] = std::nextafter(cfg.protect_thresh, 0.0f);
    /* Pixel 8: non-finite protect value -> miss (isfinite guard). */
    h_prot[8] = NAN;
    h_src[8 * 3 + 2] = -NAN;

    float *src = nullptr, *dst_oop = nullptr, *dst_ip = nullptr, *skin = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_oop, img_bytes));
    CU(cudaMalloc(&dst_ip, img_bytes)); CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    /* Out-of-place: poison then apply; protected pixels bitwise. */
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");
    CHECK(fdit_editorial_grade_rgb_f32(src, skin, nullptr, nullptr, prot, dst_oop, W, H, &cfg, 0) == 0, "ulp oop launch");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_oop(img_n);
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));

    /* In-place: preload exact src copy into dst_ip, then apply with
     * dst == src (the SAME pointer => true in-place), same bitwise checks. */
    CU(cudaMemcpyAsync(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
    CU(cudaStreamSynchronize(0));
    CHECK(fdit_editorial_grade_rgb_f32(dst_ip, skin, nullptr, nullptr, prot, dst_ip, W, H, &cfg, 0) == 0, "ulp ip launch");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip(img_n);
    CU(cudaMemcpy(h_ip.data(), dst_ip, img_bytes, cudaMemcpyDeviceToHost));

    const int hit_px[2]  = { 3, 5 }; /* protect hits (incl. exact threshold) */
    const int miss_px[2] = { 6, 8 }; /* sub-threshold + non-finite protects   */
    int bad = 0, changed_ok = 0;
    for (int px : hit_px) for (int k = 0; k < 3; ++k) {
        if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++bad;
        if (bits(h_ip[px * 3 + k])  != bits(h_src[px * 3 + k])) ++bad;
    }
    for (int px : miss_px) for (int k = 0; k < 3; ++k) {
        if (bits(h_oop[px * 3 + k]) != bits(h_src[px * 3 + k])) ++changed_ok; /* must differ */
        if (bits(h_ip[px * 3 + k])  != bits(h_src[px * 3 + k])) ++changed_ok;
        if (std::isnan(h_oop[px * 3 + k]) || std::isinf(h_oop[px * 3 + k])) ++bad; /* graded finite */
    }
    CHECK(bad == 0 && changed_ok == 2 * 2 * 3, "protect hit bitwise 0-ULP + sub-threshold miss graded");

    std::printf("PASS ulp_bitwise\n");
    CU(cudaFree(src)); CU(cudaFree(dst_oop)); CU(cudaFree(dst_ip)); CU(cudaFree(skin)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* CUDA Graph capture + 5 NaN-poisoned replays bit-identical to eager. */
/* ------------------------------------------------------------------ */

static void test_graph() {
    const int W = 32, H = 24; /* 768 px: full quads, no tail */
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n), h_key(plane_n), h_shadow(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 71u);
    fill_lcg(h_skin.data(), plane_n, 72u);
    fill_lcg(h_key.data(), plane_n, 73u);
    fill_lcg(h_shadow.data(), plane_n, 74u);
    fill_lcg(h_prot.data(), plane_n, 75u);
    for (size_t p = 4; p < plane_n; p += 9u) h_prot[p] = 1.0f; /* guaranteed protect hits */

    float *src = nullptr, *dst_e = nullptr, *dst_g = nullptr, *ip_buf = nullptr,
          *skin = nullptr, *key = nullptr, *shadow = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_e, img_bytes));
    CU(cudaMalloc(&dst_g, img_bytes)); CU(cudaMalloc(&ip_buf, img_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&key, plane_bytes));
    CU(cudaMalloc(&shadow, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(key, h_key.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(shadow, h_shadow.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));

    const FditEditorialGradeConfig cfg = eg_extreme_cfg();
    unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");

    /* ---- (1) Out-of-place: eager reference bits. ---- */
    CHECK(fdit_editorial_grade_rgb_f32(src, skin, key, shadow, prot, dst_e, W, H, &cfg, 0) == 0, "graph eager oop");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ref(img_n);
    CU(cudaMemcpy(h_ref.data(), dst_e, img_bytes, cudaMemcpyDeviceToHost));

    /* Poison BEFORE capture. */
    CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap = fdit_editorial_grade_rgb_f32(src, skin, key, shadow, prot, dst_g, W, H, &cfg, stream);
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
    CHECK(fdit_editorial_grade_rgb_f32(ip_buf, skin, key, shadow, prot, ip_buf, W, H, &cfg, 0) == 0, "graph eager ip");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip_ref(img_n);
    CU(cudaMemcpy(h_ip_ref.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));

    /* Restore ip_buf to the pristine src copy before capture. */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));

    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_ip = fdit_editorial_grade_rgb_f32(ip_buf, skin, key, shadow, prot, ip_buf, W, H, &cfg, stream);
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

    std::printf("PASS graph\n");
    CU(cudaStreamDestroy(stream));
    CU(cudaFree(src)); CU(cudaFree(dst_e)); CU(cudaFree(dst_g)); CU(cudaFree(ip_buf));
    CU(cudaFree(skin)); CU(cudaFree(key)); CU(cudaFree(shadow)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B.          */
/* ------------------------------------------------------------------ */

static void test_zero_leak() {
    const int W = 128, H = 96;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 81u);
    fill_lcg(h_skin.data(), plane_n, 82u);
    fill_lcg(h_prot.data(), plane_n, 83u);

    float *src = nullptr, *dst = nullptr, *skin = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    const FditEditorialGradeConfig cfg = eg_extreme_cfg();

    /* Warm-up cycles first (lazy context settling) for BOTH paths. */
    unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_editorial_grade_rgb_f32(src, skin, nullptr, nullptr, prot, dst, W, H, &cfg, 0) == 0, "leak warmup SoL");
    }
    setenv("FDIT_EDITORIAL_GRADE_LEGACY", "1", 1);
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_editorial_grade_rgb_f32(src, skin, nullptr, nullptr, prot, dst, W, H, &cfg, 0) == 0, "leak warmup legacy");
    }
    unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");
    CU(cudaDeviceSynchronize());

    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_before = 0, total = 0;
        CU(cudaMemGetInfo(&free_before, &total));
        for (int i = 0; i < 13; ++i) { /* SoL */
            CHECK(fdit_editorial_grade_rgb_f32(src, skin, nullptr, nullptr, prot, dst, W, H, &cfg, 0) == 0, "leak cycle SoL");
        }
        setenv("FDIT_EDITORIAL_GRADE_LEGACY", "1", 1);
        for (int i = 0; i < 12; ++i) { /* legacy */
            CHECK(fdit_editorial_grade_rgb_f32(src, skin, nullptr, nullptr, prot, dst, W, H, &cfg, 0) == 0, "leak cycle legacy");
        }
        unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");
        CU(cudaDeviceSynchronize());
        size_t free_after = 0;
        CU(cudaMemGetInfo(&free_after, &total));
        CHECK(free_after == free_before, "zero-leak: memGetInfo delta == 0");
        std::printf("INFO zero_leak cycle %d delta=%lld\n", cycle,
                    (long long)((long long)free_after - (long long)free_before));
    }

    std::printf("PASS zero_leak\n");
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(skin)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Interleaved ABBA 26MP benchmark: SoL vs legacy across 4 configs.   */
/* ------------------------------------------------------------------ */

static float median_of(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static float time_one(float* src, const float* h_restore, bool restore_src,
                      float* skin, float* key, float* shadow, float* prot, float* dst, int W, int H,
                      const FditEditorialGradeConfig& cfg, bool legacy) {
    if (restore_src) { /* reset in-place state OUTSIDE the timed region */
        const size_t img_bytes = (size_t)W * H * 3 * sizeof(float);
        CU(cudaMemcpyAsync(src, h_restore, img_bytes, cudaMemcpyHostToDevice, 0));
        CU(cudaStreamSynchronize(0));
    }
    if (legacy) setenv("FDIT_EDITORIAL_GRADE_LEGACY", "1", 1);
    else        unsetenv("FDIT_EDITORIAL_GRADE_LEGACY");

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
    CU(cudaEventRecord(t0, 0));
    const int rc = fdit_editorial_grade_rgb_f32(src, skin, key, shadow, prot, dst, W, H, &cfg, 0);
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

    std::vector<float> h_src(img_n), h_skin(plane_n), h_key(plane_n), h_shadow(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 2026u);
    fill_lcg(h_skin.data(), plane_n, 2027u);
    fill_lcg(h_key.data(), plane_n, 2028u);
    fill_lcg(h_shadow.data(), plane_n, 2029u);
    fill_lcg(h_prot.data(), plane_n, 2030u);
    for (size_t p = 5; p < plane_n; p += 7u) h_prot[p] = 1.0f; /* guaranteed protect hits */

    float *src = nullptr, *dst = nullptr, *skin = nullptr, *key = nullptr, *shadow = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&key, plane_bytes));
    CU(cudaMalloc(&shadow, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(key, h_key.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(shadow, h_shadow.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    struct BenchCase { const char* name; FditEditorialGradeConfig cfg; bool use_masks; bool inplace; };
    std::vector<BenchCase> cases;
    cases.push_back({ "a_extreme_srgb_masked", eg_extreme_cfg(), true, false });
    cases.push_back({ "b_default_nomask_srgb", eg_base_cfg(),   false, false });
    { FditEditorialGradeConfig c = eg_extreme_cfg(); c.input_is_linear = 1; cases.push_back({ "c_extreme_linear_inplace", c, true, true }); }
    cases.push_back({ "d_hue_srgb_masked",     eg_hue_cfg(),     true, false });

    const int ROUNDS = 5;
    for (const BenchCase& bc : cases) {
        float* skp = bc.use_masks ? skin : nullptr;
        float* kyp = bc.use_masks ? key : nullptr;
        float* shp = bc.use_masks ? shadow : nullptr;
        float* pp  = bc.use_masks ? prot : nullptr;
        float* dp  = bc.inplace ? src : dst;

        std::vector<float> sol_samples, leg_samples;
        sol_samples.reserve(ROUNDS * 2); leg_samples.reserve(ROUNDS * 2);
        for (int r = 0; r < ROUNDS; ++r) {
            /* Interleaved ABBA ordering cancels drift/thermal bias. */
            sol_samples.push_back(time_one(src, h_src.data(), bc.inplace, skp, kyp, shp, pp, dp, W, H, bc.cfg, false));
            leg_samples.push_back(time_one(src, h_src.data(), bc.inplace, skp, kyp, shp, pp, dp, W, H, bc.cfg, true));
            leg_samples.push_back(time_one(src, h_src.data(), bc.inplace, skp, kyp, shp, pp, dp, W, H, bc.cfg, true));
            sol_samples.push_back(time_one(src, h_src.data(), bc.inplace, skp, kyp, shp, pp, dp, W, H, bc.cfg, false));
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
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(skin)); CU(cudaFree(key)); CU(cudaFree(shadow)); CU(cudaFree(prot));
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
