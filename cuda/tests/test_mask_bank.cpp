/* ============================================================================
 * test_mask_bank.cpp -- Wave FD-W18a verification suite.
 *
 * Covers: layout static_asserts, defaults, error codes (-1/-2), overlap rules,
 * 0-ULP bit-exact passthrough, FP64 CPU reference parity (< 1e-4) across all
 * five exports, CUDA-Graph capture/replay bit-exactness, 26 MP latency
 * (< 4 ms/op) and a 3-cycle zero-byte VRAM leak check (warm-up first, then
 * cudaMemGetInfo delta == 0).
 * ==========================================================================*/

#include "fdit_mask_bank.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

/* ---- layout static_asserts (mirrored from the header for the test TU) ---- */
static_assert(sizeof(FditLumaMaskConfig)    == 24, "luma cfg size");
static_assert(alignof(FditLumaMaskConfig)   == 4,  "luma cfg align");
static_assert(sizeof(FditColorQualConfig)   == 40, "qual cfg size");
static_assert(alignof(FditColorQualConfig)  == 4,  "qual cfg align");
static_assert(sizeof(FditMaskedGradeConfig) == 48, "grade cfg size");
static_assert(alignof(FditMaskedGradeConfig)== 4,  "grade cfg align");

/* ---------------------------------------------------------------------------
 * Tiny test harness plumbing.
 * ------------------------------------------------------------------------*/
static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_EQ(a, b)                                                         \
    do {                                                                       \
        long long _va = (long long)(a), _vb = (long long)(b);                  \
        if (_va != _vb) {                                                      \
            std::printf("FAIL %s:%d: %s (%lld) != %s (%lld)\n",                \
                        __FILE__, __LINE__, #a, _va, #b, _vb);                 \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::printf("CUDA FAIL %s:%d: %s -> %s\n",                         \
                        __FILE__, __LINE__, #call, cudaGetErrorString(_e));    \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

/* NaN-aware approximate comparison (std::isnan, never x != NAN). */
static bool approx_f(float a, float b, float tol) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isnan(a) || std::isnan(b)) return false;
    return std::fabs(a - b) <= tol;
}

/* Bit-exact comparison of two float buffers via uint32_t bit patterns. */
static bool bits_equal(const float* a, const float* b, size_t n) {
    std::vector<uint32_t> ua(n), ub(n);
    std::memcpy(ua.data(), a, n * sizeof(float));
    std::memcpy(ub.data(), b, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        if (ua[i] != ub[i]) return false;   /* NaN bits compared as uint32_t */
    }
    return true;
}

/* Device upload: ALWAYS cudaMalloc'd device buffer + cudaMemcpyHostToDevice,
 * byte counts multiplied by sizeof(T). Never pass host data() to kernels. */
template <typename T>
static void upload_device(T* dst_dev, const std::vector<T>& src_host) {
    CUDA_CHECK(cudaMemcpy(dst_dev, src_host.data(), src_host.size() * sizeof(T),
                          cudaMemcpyHostToDevice));
}

template <typename T>
static void download_device(std::vector<T>& dst_host, const T* src_dev) {
    CUDA_CHECK(cudaMemcpy(dst_host.data(), src_dev, dst_host.size() * sizeof(T),
                          cudaMemcpyDeviceToHost));
}

/* Poison a device buffer with a recognizable pattern before graph work. */
template <typename T>
static void poison_device(T* dst_dev, size_t count, T pattern) {
    std::vector<T> v(count, pattern);
    upload_device(dst_dev, v);
}

/* ---------------------------------------------------------------------------
 * FP64 CPU reference -- mirrors the device math exactly (same constants and
 * same deterministic gamut bisection loop), computed in double precision.
 * ------------------------------------------------------------------------*/
static double ref_clamp01(double x) { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); }

static double ref_smoothstep(double e0, double e1, double x) {
    double t = ref_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0 - 2.0 * t);
}

static double ref_srgb_to_linear(double c) {
    c = ref_clamp01(c);
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

static double ref_linear_to_srgb(double c) {
    c = c < 0.0 ? 0.0 : c;
    return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

static void ref_rgb_to_oklab(double r, double g, double b, double& L, double& A, double& B) {
    /* Exact Ottosson M1 rows (NOT transposed); mirrors the device kernel. */
    double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    double lc = std::cbrt(l), mc = std::cbrt(m), sc = std::cbrt(s);
    L = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
    A = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
    B = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
}

static bool ref_oklab_in_gamut(double L, double A, double B, double& r, double& g, double& b) {
    double l_ = L + 0.3963377774 * A + 0.2158037573 * B;
    double m_ = L - 0.1055613458 * A - 0.0638541728 * B;
    double s_ = L - 0.0894841775 * A - 1.2914855480 * B;
    double l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193963 * s;
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    return (r >= 0.0 && r <= 1.0 && g >= 0.0 && g <= 1.0 && b >= 0.0 && b <= 1.0);
}

/* Gamut-safe OkLCh -> linear RGB with the same fixed-iteration bisection the
 * device kernel uses (deterministic parity even near gamut boundaries). */
static void ref_oklch_to_rgb_safe(double L, double C, double h_rad,
                                  double& r, double& g, double& b) {
    L = ref_clamp01(L);
    C = C < 0.0 ? 0.0 : C;
    double ca = std::cos(h_rad), sa = std::sin(h_rad);
    double lo_t = 0.0, hi_t = 1.0;
    if (!ref_oklab_in_gamut(L, C * ca, C * sa, r, g, b)) {
        for (int i = 0; i < 32; ++i) {
            double mid = 0.5 * (lo_t + hi_t);
            if (ref_oklab_in_gamut(L, C * mid * ca, C * mid * sa, r, g, b)) lo_t = mid;
            else hi_t = mid;
        }
        ref_oklab_in_gamut(L, C * lo_t * ca, C * lo_t * sa, r, g, b);
    }
}

static void ref_luma_pixel(const float* px, const FditLumaMaskConfig& cfg, double& out) {
    double lr = cfg.input_is_linear ? px[0] : ref_srgb_to_linear(px[0]);
    double lg = cfg.input_is_linear ? px[1] : ref_srgb_to_linear(px[1]);
    double lb = cfg.input_is_linear ? px[2] : ref_srgb_to_linear(px[2]);
    double L, A, B;
    ref_rgb_to_oklab(lr, lg, lb, L, A, B);
    L = ref_clamp01(L);

    double k = (double)cfg.degree;
    double m = 0.0;
    switch (cfg.mode) {
    case FDIT_LUMO_LIGHTS:   m = std::pow(L, k); break;
    case FDIT_LUMO_DARKS:    m = std::pow(1.0 - L, k); break;
    case FDIT_LUMO_MIDTONES:
        if (cfg.degree == 1) m = 4.0 * L * (1.0 - L);
        else {
            double base = 1.0 - std::pow(L, k) - std::pow(1.0 - L, k);
            double peak = 1.0 - std::pow(2.0, 1.0 - k);
            m = base / peak;
        }
        break;
    default: {
        double zc = (L - cfg.zone_center) / cfg.zone_width;
        m = std::exp(-0.5 * zc * zc);
        break;
    }
    }
    out = std::pow(ref_clamp01(m), (double)cfg.gamma);
}

static void ref_qual_pixel(const float* px, const FditColorQualConfig& cfg, double& out) {
    double lr = cfg.input_is_linear ? px[0] : ref_srgb_to_linear(px[0]);
    double lg = cfg.input_is_linear ? px[1] : ref_srgb_to_linear(px[1]);
    double lb = cfg.input_is_linear ? px[2] : ref_srgb_to_linear(px[2]);
    double L, A, B;
    ref_rgb_to_oklab(lr, lg, lb, L, A, B);

    double C = std::sqrt(A * A + B * B);
    double h_deg = std::atan2(B, A) * (180.0 / M_PI);

    double dh = h_deg - cfg.hue_center_deg;
    dh = std::fmod(dh + 540.0, 360.0) - 180.0;

    double hue_g = std::exp(-0.5 * (dh / cfg.hue_width_deg) * (dh / cfg.hue_width_deg));

    /* Mirror device clamp: cs_lo >= 0 so neutral gray never leaks through a
     * negative lower edge of the chroma band. */
    double cs_lo_ref = std::max(0.0, (double)(cfg.chroma_min - cfg.chroma_softness));
    double chroma_band = ref_smoothstep(cs_lo_ref,
                                        cfg.chroma_min + cfg.chroma_softness, C) *
                         (1.0 - ref_smoothstep(cfg.chroma_max - cfg.chroma_softness,
                                               cfg.chroma_max + cfg.chroma_softness, C));

    double luma_band = ref_smoothstep(cfg.luma_min - cfg.luma_softness,
                                      cfg.luma_min + cfg.luma_softness, L) *
                       (1.0 - ref_smoothstep(cfg.luma_max - cfg.luma_softness,
                                             cfg.luma_max + cfg.luma_softness, L));

    out = ref_clamp01(hue_g * chroma_band * luma_band * (double)cfg.strength);
}

static void ref_grade_pixel(const float* src_px, float mask_v, float protect_v,
                            const FditMaskedGradeConfig& cfg, float& r_out, float& g_out, float& b_out) {
    double mw = mask_v >= 0.0 ? ref_clamp01((double)mask_v) : 1.0;   /* mask absent => 1 */
    double pw = protect_v >= 0.0 ? ref_clamp01((double)protect_v) : 0.0;
    double w = mw * (1.0 - pw) * (double)cfg.opacity;

    if (!(w > 1e-7)) {   /* exact passthrough handled by caller via bits */
        r_out = src_px[0]; g_out = src_px[1]; b_out = src_px[2];
        return;
    }

    double lr = cfg.input_is_linear ? src_px[0] : ref_srgb_to_linear(src_px[0]);
    double lg = cfg.input_is_linear ? src_px[1] : ref_srgb_to_linear(src_px[1]);
    double lb = cfg.input_is_linear ? src_px[2] : ref_srgb_to_linear(src_px[2]);

    double L, A, B;
    ref_rgb_to_oklab(lr, lg, lb, L, A, B);
    L = ref_clamp01(L);

    double C = std::sqrt(A * A + B * B);
    double h_rad = std::atan2(B, A);

    const double toe = cfg.shadow_toe_clear;
    const double denom = std::max(1.0 - toe * std::exp(-(1.0 / 0.24) * (1.0 / 0.24)), 0.5);
    L = ref_clamp01((L - toe * std::exp(-(L / 0.24) * (L / 0.24))) / denom);

    L = ref_clamp01(cfg.pivot + (L * std::pow(2.0, cfg.exposure_ev * 0.33) - cfg.pivot) * cfg.contrast);

    if (L > cfg.highlight_knee) {
        L = cfg.highlight_knee + (cfg.highlight_ceiling - cfg.highlight_knee) *
            std::tanh((L - cfg.highlight_knee) / std::max<double>(cfg.highlight_ceiling - cfg.highlight_knee, 1e-4));
    }

    C *= cfg.chroma_gain * (1.0 - cfg.hi_chroma_taper *
         ref_smoothstep(cfg.highlight_knee, cfg.highlight_ceiling, L));

    double e_L = 4.0 * L * (1.0 - L) * ref_smoothstep(0.12, 0.28, L);
    L = ref_clamp01(L - cfg.subtractive_density * e_L * std::pow(C < 0.0 ? 0.0 : C, 1.35));

    h_rad += cfg.hue_shift_deg * (M_PI / 180.0);

    double gr, gg, gb;
    ref_oklch_to_rgb_safe(L, C, h_rad, gr, gg, gb);

    if (!cfg.input_is_linear) {
        gr = ref_linear_to_srgb(gr);
        gg = ref_linear_to_srgb(gg);
        gb = ref_linear_to_srgb(gb);
    }

    r_out = (float)(src_px[0] * (1.0 - w) + gr * w);
    g_out = (float)(src_px[1] * (1.0 - w) + gg * w);
    b_out = (float)(src_px[2] * (1.0 - w) + gb * w);
}

/* ---------------------------------------------------------------------------
 * Test image: deterministic patches incl. bright skin highlight and deep BG
 * shadow so the anti-glare ceiling and toe-clearance paths are exercised.
 * ------------------------------------------------------------------------*/
static const int TW = 64, TH = 48;
static const size_t TN = (size_t)TW * TH;

static void build_test_image(std::vector<float>& img) {
    img.assign(TN * 3u, 0.2f);
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            size_t i = (size_t)y * TW + x;
            float r = 0.2f + 0.6f * (float)((x * 7 + y * 13) % 31) / 30.0f;
            float g = 0.2f + 0.6f * (float)((x * 5 + y * 11) % 29) / 28.0f;
            float b = 0.2f + 0.6f * (float)((x * 3 + y * 17) % 23) / 22.0f;
            if (y >= 8 && y < 20 && x >= 8 && x < 32) {          /* skin patch   */
                r = 0.93f; g = 0.76f; b = 0.65f;                 /* bright skin  */
            } else if (y >= 30 && y < 44 && x >= 36 && x < 60) { /* BG shadow    */
                r = 0.05f; g = 0.045f; b = 0.06f;                /* deep shadow  */
            } else if (y >= 2 && y < 6 && x >= 40 && x < 56) {   /* orange pop   */
                r = 0.95f; g = 0.45f; b = 0.10f;
            } else if (y >= 22 && y < 26 && x >= 2 && x < 12) {  /* near-white   */
                r = g = b = 0.99f;
            }
            img[i * 3u + 0] = r; img[i * 3u + 1] = g; img[i * 3u + 2] = b;
        }
    }
}

/* ---------------------------------------------------------------------------
 * Test bodies.
 * ------------------------------------------------------------------------*/

static void test_defaults_and_null_safety() {
    FditLumaMaskConfig l{}; FditColorQualConfig q{}; FditMaskedGradeConfig gr{};
    fdit_mask_bank_default_configs(&l, &q, &gr);
    CHECK_EQ(l.mode, FDIT_LUMO_LIGHTS);
    CHECK_EQ(l.degree, 3);
    CHECK(approx_f(l.zone_center, 0.5f, 1e-6f));
    CHECK(approx_f(l.zone_width, 0.12f, 1e-6f));
    CHECK(approx_f(l.gamma, 1.0f, 1e-6f));
    CHECK_EQ(l.input_is_linear, 0);
    CHECK(q.hue_width_deg >= 2.0f && q.hue_width_deg <= 180.0f);
    CHECK(q.strength >= 0.0f && q.strength <= 1.0f);
    CHECK(approx_f(gr.pivot, 0.48f, 1e-6f));
    CHECK(approx_f(gr.highlight_ceiling, 0.95f, 1e-6f));
    CHECK(approx_f(gr.highlight_knee, 0.72f, 1e-6f));

    /* Each pointer independently NULL-safe (must not crash). */
    fdit_mask_bank_default_configs(nullptr, &q, nullptr);
    fdit_mask_bank_default_configs(&l, nullptr, nullptr);
    fdit_mask_bank_default_configs(nullptr, nullptr, &gr);
    fdit_mask_bank_default_configs(nullptr, nullptr, nullptr);

    /* NULL configs rejected with -1 by every kernel API. */
    float* d_src = nullptr; float* d_out = nullptr; float* d_a = nullptr; float* d_b = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_src, TN * 3u * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, TN * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_a, TN * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_b, TN * sizeof(float)));

    FditLumaMaskConfig lc{}; FditColorQualConfig qc{}; FditMaskedGradeConfig gc{};
    fdit_mask_bank_default_configs(&lc, &qc, &gc);

    CHECK_EQ(fdit_luma_mask_f32(nullptr, d_out, TW, TH, &lc, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_luma_mask_f32(d_src, nullptr, TW, TH, &lc, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, nullptr, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_color_qualifier_mask_f32(nullptr, d_out, TW, TH, &qc, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, nullptr, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_mask_algebra_f32(nullptr, d_b, d_out, TW, TH, FDIT_MASK_OP_INTERSECT, 1.0f, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_mask_algebra_f32(d_a, nullptr, d_out, TW, TH, FDIT_MASK_OP_INTERSECT, 1.0f, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_masked_grade_rgb_f32(nullptr, d_out ? d_a : nullptr, nullptr, nullptr, TW, TH, &gc, 0), FDIT_STATUS_INVALID_ARG);

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_a));   CUDA_CHECK(cudaFree(d_b));
}

static void test_error_codes_and_overlap() {
    float* d_src = nullptr; float* d_out = nullptr; float* d_a = nullptr; float* d_b = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_src, TN * 3u * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, TN * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_a, TN * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_b, TN * sizeof(float)));

    /* Invalid dims -> -1 */
    FditLumaMaskConfig lc{}; FditColorQualConfig qc{}; FditMaskedGradeConfig gc{};
    fdit_mask_bank_default_configs(&lc, &qc, &gc);
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, 0, TH, &lc, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, -3, &lc, 0), FDIT_STATUS_INVALID_ARG);

    /* Out-of-range params -> -1 */
    FditLumaMaskConfig bad = lc; bad.gamma = 5.0f;
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &bad, 0), FDIT_STATUS_INVALID_ARG);
    bad = lc; bad.mode = FDIT_LUMO_LIGHTS; bad.degree = 7;
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &bad, 0), FDIT_STATUS_INVALID_ARG);
    bad = lc; bad.mode = FDIT_LUMO_ZONE; bad.zone_width = 0.001f;
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &bad, 0), FDIT_STATUS_INVALID_ARG);
    bad = lc; bad.mode = FDIT_LUMO_ZONE; bad.zone_center = 1.5f;
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &bad, 0), FDIT_STATUS_INVALID_ARG);

    FditColorQualConfig badq = qc; badq.hue_width_deg = 1.0f;
    CHECK_EQ(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, &badq, 0), FDIT_STATUS_INVALID_ARG);
    badq = qc; badq.chroma_max = badq.chroma_min;   /* must be strictly greater */
    CHECK_EQ(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, &badq, 0), FDIT_STATUS_INVALID_ARG);

    float* d_dst = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_dst, TN * 3u * sizeof(float)));

    FditMaskedGradeConfig badg = gc; badg.highlight_knee = badg.highlight_ceiling;
    CHECK_EQ(fdit_masked_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, TW, TH, &badg, 0),
             FDIT_STATUS_INVALID_ARG);   /* knee must be < ceiling */

    /* Misaligned device pointer -> -1 (checked before anything else). */
    CHECK_EQ(fdit_luma_mask_f32((const float*)((const char*)d_src + 1), d_out, TW, TH, &lc, 0),
             FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_masked_grade_rgb_f32(d_src, (float*)((char*)d_dst + 1), nullptr, nullptr,
                                       TW, TH, &gc, 0), FDIT_STATUS_INVALID_ARG);

    /* Algebra: invalid op and non-positive feather gamma -> -1 */
    CHECK_EQ(fdit_mask_algebra_f32(d_a, d_b, d_out, TW, TH, 6 /* bogus */, 1.0f, 0), FDIT_STATUS_INVALID_ARG);
    CHECK_EQ(fdit_mask_algebra_f32(d_a, d_b, d_out, TW, TH, FDIT_MASK_OP_INTERSECT, 0.0f, 0), FDIT_STATUS_INVALID_ARG);

    /* Overlap rules via offset views of shared allocations. */
    float* big = nullptr;      /* holds 'a' plus slack for offset views */
    float* mbase = nullptr;    /* holds mask/protect views               */
    CUDA_CHECK(cudaMalloc((void**)&big, (TN + 8u) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&mbase, (TN + 8u) * sizeof(float)));

    /* Exact out==a is ALLOWED (in-place algebra). */
    CHECK_EQ(fdit_mask_algebra_f32(big, d_b, big /* out == a exactly */, TW, TH,
                                   FDIT_MASK_OP_INVERT, 1.0f, 0), FDIT_STATUS_OK);
    /* Partial out/a overlap -> -2. */
    CHECK_EQ(fdit_mask_algebra_f32(big, d_b, big + 1, TW, TH,
                                   FDIT_MASK_OP_INTERSECT, 1.0f, 0), FDIT_STATUS_OVERLAP);
    /* Auxiliary b overlapping a -> -2. */
    CHECK_EQ(fdit_mask_algebra_f32(big, big + 2, d_out, TW, TH,
                                   FDIT_MASK_OP_INTERSECT, 1.0f, 0), FDIT_STATUS_OVERLAP);
    /* Auxiliary b overlapping out -> -2. */
    CHECK_EQ(fdit_mask_algebra_f32(big, d_out + 1, d_out, TW, TH,
                                   FDIT_MASK_OP_UNION, 1.0f, 0), FDIT_STATUS_OVERLAP);

    /* Grade overlap cases use a tiny 8x8 frame so the ALLOWED in-place case
     * stays inside the shared allocations; rejected cases never launch. */
    const int OW = 8, OH = 8;
    /* Partial dst/src overlap -> -2. */
    CHECK_EQ(fdit_masked_grade_rgb_f32(big /* src view */, big + 1 /* partial dst */, nullptr, nullptr,
                                       OW, OH, &gc, 0), FDIT_STATUS_OVERLAP);
    /* Grade: exact dst==src in-place is ALLOWED. */
    CHECK_EQ(fdit_masked_grade_rgb_f32(big, big /* in-place */, nullptr, nullptr,
                                       OW, OH, &gc, 0), FDIT_STATUS_OK);
    /* Mask overlapping src -> -2. */
    CHECK_EQ(fdit_masked_grade_rgb_f32(big, d_dst, big + 4 /* overlaps src */, nullptr,
                                       OW, OH, &gc, 0), FDIT_STATUS_OVERLAP);
    /* Protect overlapping dst -> -2. */
    CHECK_EQ(fdit_masked_grade_rgb_f32(big, d_dst + 1 /* partial dst */, nullptr,
                                       (float*)((char*)d_dst + 4), OW, OH, &gc, 0),
             FDIT_STATUS_OVERLAP);
    /* Mask overlapping protect -> -2. */
    CHECK_EQ(fdit_masked_grade_rgb_f32(big, d_dst, mbase, mbase + 1,
                                       OW, OH, &gc, 0), FDIT_STATUS_OVERLAP);

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_a));   CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_dst)); CUDA_CHECK(cudaFree(big)); CUDA_CHECK(cudaFree(mbase));
}

static void test_luma_parity() {
    std::vector<float> img; build_test_image(img);
    float *d_src = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_src, img.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, TN * sizeof(float)));
    upload_device(d_src, img);

    const int modes[] = {FDIT_LUMO_LIGHTS, FDIT_LUMO_DARKS, FDIT_LUMO_MIDTONES};
    std::vector<float> got(TN);
    for (int mi = 0; mi < 3; ++mi) {
        for (int deg = 1; deg <= 6; ++deg) {
            FditLumaMaskConfig cfg{}; fdit_mask_bank_default_configs(&cfg, nullptr, nullptr);
            cfg.mode = modes[mi]; cfg.degree = deg; cfg.gamma = 1.4f;
            poison_device(d_out, TN, -777.0f);
            CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &cfg, 0), FDIT_STATUS_OK);
            download_device(got, d_out);
            for (size_t i = 0; i < TN; ++i) {
                double want = 0.0; ref_luma_pixel(&img[i * 3u], cfg, want);
                if (!approx_f(got[i], (float)want, 1e-4f)) {
                    std::printf("FAIL luma mode=%d deg=%d px=%zu got=%g want=%g\n",
                                cfg.mode, cfg.degree, i, got[i], want);
                    ++g_failures; break;
                }
            }
        }
    }

    /* Zone mode sweep. */
    for (float zc : {0.2f, 0.5f}) {
        for (float zw : {0.05f, 0.3f}) {
            FditLumaMaskConfig cfg{}; fdit_mask_bank_default_configs(&cfg, nullptr, nullptr);
            cfg.mode = FDIT_LUMO_ZONE; cfg.zone_center = zc; cfg.zone_width = zw; cfg.gamma = 2.2f;
            CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &cfg, 0), FDIT_STATUS_OK);
            download_device(got, d_out);
            for (size_t i = 0; i < TN; ++i) {
                double want = 0.0; ref_luma_pixel(&img[i * 3u], cfg, want);
                if (!approx_f(got[i], (float)want, 1e-4f)) {
                    std::printf("FAIL zone zc=%g zw=%g px=%zu got=%g want=%g\n", zc, zw, i, got[i], want);
                    ++g_failures; break;
                }
            }
        }
    }

    /* Linear-input variant. */
    FditLumaMaskConfig cfg{}; fdit_mask_bank_default_configs(&cfg, nullptr, nullptr);
    cfg.mode = FDIT_LUMO_DARKS; cfg.degree = 4; cfg.input_is_linear = 1; cfg.gamma = 0.75f;
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &cfg, 0), FDIT_STATUS_OK);
    download_device(got, d_out);
    for (size_t i = 0; i < TN; ++i) {
        double want = 0.0; ref_luma_pixel(&img[i * 3u], cfg, want);
        CHECK(approx_f(got[i], (float)want, 1e-4f));
    }

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_out));
}

static void test_qualifier_parity() {
    std::vector<float> img; build_test_image(img);
    float *d_src = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_src, img.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, TN * sizeof(float)));
    upload_device(d_src, img);

    std::vector<float> got(TN);
    const float hues[] = {15.0f, 90.0f, 210.0f, 359.5f};   /* incl. wrap-around */
    for (float hc : hues) {
        FditColorQualConfig cfg{}; fdit_mask_bank_default_configs(nullptr, &cfg, nullptr);
        cfg.hue_center_deg = hc; cfg.hue_width_deg = 40.0f;
        cfg.chroma_min = 0.02f; cfg.chroma_max = 0.30f; cfg.chroma_softness = 0.04f;
        cfg.luma_min = 0.10f; cfg.luma_max = 0.96f; cfg.luma_softness = 0.10f;
        CHECK_EQ(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, &cfg, 0), FDIT_STATUS_OK);
        download_device(got, d_out);
        for (size_t i = 0; i < TN; ++i) {
            double want = 0.0; ref_qual_pixel(&img[i * 3u], cfg, want);
            if (!approx_f(got[i], (float)want, 1e-4f)) {
                std::printf("FAIL qual hue=%g px=%zu got=%g want=%g\n", hc, i, got[i], want);
                ++g_failures; break;
            }
        }
    }

    /* strength=0 must yield an all-zero mask. */
    FditColorQualConfig cfg{}; fdit_mask_bank_default_configs(nullptr, &cfg, nullptr);
    cfg.strength = 0.0f;
    poison_device(d_out, TN, 42.0f);
    CHECK_EQ(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, &cfg, 0), FDIT_STATUS_OK);
    download_device(got, d_out);
    for (size_t i = 0; i < TN; ++i) CHECK_EQ(got[i], 0.0f);

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_out));
}

static void test_algebra_parity() {
    std::vector<float> a(TN), b(TN);
    for (size_t i = 0; i < TN; ++i) {
        a[i] = (float)(((i * 37) % 101)) / 100.0f;          /* clamp-range values */
        b[i] = (float)(((i * 53 + 7) % 97)) / 96.0f;        /* some > 1 to clamp   */
        if (i % 13 == 0) b[i] = -0.25f;                     /* negative clamps too */
    }
    float *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_a, TN * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_b, TN * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, TN * sizeof(float)));
    upload_device(d_a, a); upload_device(d_b, b);

    const int ops[] = {FDIT_MASK_OP_INTERSECT, FDIT_MASK_OP_SUBTRACT, FDIT_MASK_OP_UNION,
                       FDIT_MASK_OP_INVERT, FDIT_MASK_OP_MIN, FDIT_MASK_OP_MAX};
    std::vector<float> got(TN);
    for (int op : ops) {
        for (float fg : {1.0f, 2.2f}) {
            CHECK_EQ(fdit_mask_algebra_f32(d_a, d_b, d_out, TW, TH, op, fg, 0), FDIT_STATUS_OK);
            download_device(got, d_out);
            for (size_t i = 0; i < TN; ++i) {
                double av = a[i] < 0.0 ? 0.0 : (a[i] > 1.0 ? 1.0 : a[i]);
                double bv = b[i] < 0.0 ? 0.0 : (b[i] > 1.0 ? 1.0 : b[i]);
                double m;
                switch (op) {
                case FDIT_MASK_OP_INTERSECT: m = av * bv; break;
                case FDIT_MASK_OP_SUBTRACT:  m = av * (1.0 - bv); break;
                case FDIT_MASK_OP_UNION:     m = 1.0 - (1.0 - av) * (1.0 - bv); break;
                case FDIT_MASK_OP_INVERT:    m = 1.0 - av; break;
                case FDIT_MASK_OP_MIN:       m = av < bv ? av : bv; break;
                default:                     m = av > bv ? av : bv; break;
                }
                m = ref_clamp01(m);
                double want = std::pow(m, (double)fg);
                if (!approx_f(got[i], (float)want, 1e-4f)) {
                    std::printf("FAIL algebra op=%d fg=%g px=%zu got=%g want=%g\n", op, fg, i, got[i], want);
                    ++g_failures; break;
                }
            }
        }
    }

    /* INVERT tolerates a NULL b buffer. */
    CHECK_EQ(fdit_mask_algebra_f32(d_a, nullptr, d_out, TW, TH, FDIT_MASK_OP_INVERT, 1.0f, 0), FDIT_STATUS_OK);

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_out));
}

static void test_grade_parity_and_zero_ulp() {
    std::vector<float> img; build_test_image(img);
    std::vector<float> mask(TN, 0.0f), protect(TN, 0.0f);

    /* Mask: skin patch graded; protect: orange pop protected inside mask? keep
     * protect on the shadow patch only so both paths are exercised. */
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            size_t i = (size_t)y * TW + x;
            if (y >= 8 && y < 20 && x >= 8 && x < 32) mask[i] = 1.0f;      /* skin region */
            if (y >= 8 && y < 20 && x >= 12 && x < 24) mask[i] = 0.5f;     /* feathered band */
            if (y >= 30 && y < 44 && x >= 36 && x < 60) protect[i] = 1.0f; /* BG shadow protect */
        }
    }

    float *d_src = nullptr, *d_dst = nullptr, *d_m = nullptr, *d_p = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_src, img.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_dst, img.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_m, TN * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_p, TN * sizeof(float)));
    upload_device(d_src, img); upload_device(d_m, mask); upload_device(d_p, protect);

    /* Two grade configs: skin-highlight anti-glare ceiling + BG-shadow toe. */
    FditMaskedGradeConfig cfgA{}; fdit_mask_bank_default_configs(nullptr, nullptr, &cfgA);
    cfgA.exposure_ev = 0.35f; cfgA.contrast = 1.15f; cfgA.shadow_toe_clear = 0.06f;
    cfgA.highlight_ceiling = 0.835f; cfgA.highlight_knee = 0.72f;   /* skin example! */
    cfgA.chroma_gain = 1.1f; cfgA.subtractive_density = 0.25f; cfgA.hi_chroma_taper = 0.45f;
    cfgA.hue_shift_deg = -8.0f; cfgA.opacity = 0.9f;

    FditMaskedGradeConfig cfgB{}; fdit_mask_bank_default_configs(nullptr, nullptr, &cfgB);
    cfgB.exposure_ev = -0.5f; cfgB.contrast = 0.8f; cfgB.shadow_toe_clear = 0.12f;
    cfgB.highlight_ceiling = 0.98f; cfgB.highlight_knee = 0.88f;
    cfgB.chroma_gain = 0.9f; cfgB.subtractive_density = 0.4f; cfgB.hi_chroma_taper = 0.6f;
    cfgB.hue_shift_deg = 12.0f; cfgB.opacity = 1.0f;

    std::vector<float> got(img.size());
    for (const FditMaskedGradeConfig* cfg : {&cfgA, &cfgB}) {
        poison_device(d_dst, img.size(), -999.0f);
        CHECK_EQ(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, d_p, TW, TH, cfg, 0), FDIT_STATUS_OK);
        download_device(got, d_dst);

        for (size_t i = 0; i < TN; ++i) {
            float mv = mask[i], pv = protect[i];
            double mw = ref_clamp01((double)mv);
            double pw = ref_clamp01((double)pv);
            double w = mw * (1.0 - pw) * (double)cfg->opacity;

            if (!(w > 1e-7)) {
                /* STRICT 0-ULP: exact uint32 bits must be preserved. */
                uint32_t want_bits[3] = {0, 0, 0}; uint32_t got_bits[3] = {0, 0, 0};
                std::memcpy(const_cast<uint32_t*>(want_bits), &img[i * 3u], sizeof(float) * 3u);
                std::memcpy(const_cast<uint32_t*>(got_bits), &got[i * 3u], sizeof(float) * 3u);
                if (want_bits[0] != got_bits[0] || want_bits[1] != got_bits[1] || want_bits[2] != got_bits[2]) {
                    std::printf("FAIL zero-ULP px=%zu w=%g bits %08x/%08x/%08x vs %08x/%08x/%08x\n",
                                i, w, want_bits[0], want_bits[1], want_bits[2],
                                got_bits[0], got_bits[1], got_bits[2]);
                    ++g_failures; break;
                }
            } else {
                float rr, gg, bb;
                ref_grade_pixel(&img[i * 3u], mv >= 0.0f ? mv : -1.0f, pv >= 0.0f ? pv : -1.0f, *cfg, rr, gg, bb);
                if (!approx_f(got[i * 3u + 0], rr, 1e-4f) || !approx_f(got[i * 3u + 1], gg, 1e-4f) ||
                    !approx_f(got[i * 3u + 2], bb, 1e-4f)) {
                    std::printf("FAIL grade px=%zu got=(%g,%g,%g) want=(%g,%g,%g)\n",
                                i, got[i * 3u], got[i * 3u + 1], got[i * 3u + 2], rr, gg, bb);
                    ++g_failures; break;
                }
            }
        }

        /* Sanity: the graded region actually changed somewhere (skin highlight). */
        bool changed = false;
        for (int y = 8; y < 20 && !changed; ++y) {
            for (int x = 8; x < 32 && !changed; ++x) {
                size_t i = (size_t)y * TW + x;
                if (mask[i] > 0.5f && protect[i] == 0.0f) {
                    for (int c = 0; c < 3; ++c) {
                        if (got[i * 3u + c] != img[i * 3u + c]) { changed = true; break; }
                    }
                }
            }
        }
        CHECK(changed);
    }

    /* Dedicated pure-zero-ULP proof: mask all zero => every bit untouched. */
    std::vector<float> zero_mask(TN, 0.0f);
    upload_device(d_m, zero_mask);
    poison_device(d_dst, img.size(), -999.0f);
    CHECK_EQ(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, nullptr, TW, TH, &cfgA, 0), FDIT_STATUS_OK);
    download_device(got, d_dst);
    CHECK(bits_equal(img.data(), got.data(), img.size()));

    /* Protect-all-ones also yields full bit-exact passthrough. */
    std::vector<float> one_protect(TN, 1.0f);
    upload_device(d_p, one_protect);
    std::vector<float> half_mask(TN, 0.5f); upload_device(d_m, half_mask);
    poison_device(d_dst, img.size(), -999.0f);
    CHECK_EQ(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, d_p, TW, TH, &cfgB, 0), FDIT_STATUS_OK);
    download_device(got, d_dst);
    CHECK(bits_equal(img.data(), got.data(), img.size()));

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_m));   CUDA_CHECK(cudaFree(d_p));
}

/* White (1,1,1) round-trip: exact Ottosson M1 rows map white to neutral
 * Oklab L=1, A=B=0, and the gamut-safe inverse returns white again. */
static void test_oklab_white_roundtrip() {
    double L, A, B;
    ref_rgb_to_oklab(1.0, 1.0, 1.0, L, A, B);
    /* M2 rounding for white leaves ~1e-7 residual in A/B; relax to <1e-6. */
    CHECK(std::fabs(L - 1.0) < 1e-6 && std::fabs(A) < 1e-6 && std::fabs(B) < 1e-6);

    double C = std::sqrt(A * A + B * B);
    double h = std::atan2(B, A);
    double r, g, b;
    ref_oklch_to_rgb_safe(L, C, h, r, g, b);
    CHECK(std::fabs(r - 1.0) < 1e-6 && std::fabs(g - 1.0) < 1e-6 && std::fabs(b - 1.0) < 1e-6);

    /* GPU white round-trip: a pure white pixel must NOT leak through the
     * qualifier chroma band even when chroma_min - softness goes negative
     * (device cs_lo >= 0 clamp); mask stays finite and negligible. */
    std::vector<float> white(3u, 1.0f);
    float* d_src = nullptr; float* d_msk = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_src, white.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_msk, sizeof(float)));
    upload_device(d_src, white);
    poison_device(d_msk, 1u, -999.0f);

    FditColorQualConfig qcfg{}; fdit_mask_bank_default_configs(nullptr, &qcfg, nullptr);
    CHECK_EQ(fdit_color_qualifier_mask_f32(d_src, d_msk, 1, 1, &qcfg, 0), FDIT_STATUS_OK);
    std::vector<float> msk(1u);
    download_device(msk, d_msk);
    CHECK(std::isfinite(msk[0]) && std::fabs(msk[0]) < 1e-6f);

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_msk));
}

static void test_nan_handling() {
    /* Rule (5): use std::isnan / std::isfinite and compare bits via uint32_t.
     * NaN inputs are sanitized to finite black inside the kernels, so output
     * must be finite with identical bit patterns across runs (determinism). */
    std::vector<float> img(4u * 4u * 3u, 0.5f);
    img[0] = NAN; img[1] = NAN; img[2] = NAN;   /* pixel 0 is NaN */

    float* d_src = nullptr; float* d_o1 = nullptr; float* d_o2 = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_src, img.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_o1, 16u * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_o2, 16u * sizeof(float)));
    upload_device(d_src, img);

    FditLumaMaskConfig cfg{}; fdit_mask_bank_default_configs(&cfg, nullptr, nullptr);
    cfg.mode = FDIT_LUMO_LIGHTS; cfg.degree = 3;

    CHECK_EQ(fdit_luma_mask_f32(d_src, d_o1, 4, 4, &cfg, 0), FDIT_STATUS_OK);
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_o2, 4, 4, &cfg, 0), FDIT_STATUS_OK);

    std::vector<float> o1(16u), o2(16u);
    download_device(o1, d_o1); download_device(o2, d_o2);

    CHECK(std::isfinite(o1[0]));        /* sanitized: never NaN/Inf out */
    uint32_t b1 = 0, b2 = 0;           /* NaN bits compared via uint32_t */
    std::memcpy(&b1, &o1[0], sizeof(float));
    std::memcpy(&b2, &o2[0], sizeof(float));
    CHECK_EQ((long long)b1, (long long)b2);         /* deterministic NaN bits */

    /* NaN config params are rejected (-1) rather than silently accepted. */
    FditLumaMaskConfig bad{}; fdit_mask_bank_default_configs(&bad, nullptr, nullptr);
    bad.gamma = NAN;
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_o1, 4, 4, &bad, 0), FDIT_STATUS_INVALID_ARG);

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_o1)); CUDA_CHECK(cudaFree(d_o2));
}

static void test_cuda_graph_capture_replay() {
    std::vector<float> img; build_test_image(img);
    float *d_src = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_src, img.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_out, TN * sizeof(float)));
    upload_device(d_src, img);

    FditLumaMaskConfig cfg{}; fdit_mask_bank_default_configs(&cfg, nullptr, nullptr);
    cfg.mode = FDIT_LUMO_MIDTONES; cfg.degree = 5; cfg.gamma = 1.8f;

    /* Reference direct run (also serves as warm-up). */
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &cfg, 0), FDIT_STATUS_OK);
    std::vector<float> direct(TN);
    download_device(direct, d_out);

    /* Poison the output buffer BEFORE capture and before each replay. */
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CHECK_EQ(fdit_luma_mask_f32(d_src, d_out, TW, TH, &cfg, stream), FDIT_STATUS_OK);
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(graph != nullptr);

    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0ULL));

    std::vector<float> rep1(TN), rep2(TN);
    poison_device(d_out, TN, -12345.0f);
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    download_device(rep1, d_out);

    poison_device(d_out, TN, -54321.0f);   /* poison again before replay #2 */
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    download_device(rep2, d_out);

    /* Bit-exact parity: replay == direct run == repeated replay. */
    CHECK(bits_equal(direct.data(), rep1.data(), TN));
    CHECK(bits_equal(rep1.data(), rep2.data(), TN));

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_out));
}

static void test_latency_and_vram_leak() {
    const int W = 6240, H = 4160;                 /* 26 MP */
    const size_t N = (size_t)W * H;

    float *d_rgb = nullptr, *d_dst = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_rgb, N * 3u * sizeof(float)));   /* ~311 MB */
    CUDA_CHECK(cudaMalloc((void**)&d_dst, N * 3u * sizeof(float)));   /* ~311 MB */
    CUDA_CHECK(cudaMalloc((void**)&d_a,   N * sizeof(float)));        /* ~104 MB */
    CUDA_CHECK(cudaMalloc((void**)&d_b,   N * sizeof(float)));        /* ~104 MB */
    CUDA_CHECK(cudaMalloc((void**)&d_out, N * sizeof(float)));        /* ~104 MB */

    /* Populate every buffer with a deterministic finite byte pattern before
     * benchmarking -- never read uninitialized VRAM (byte pattern yields
     * finite floats; d_out is overwritten by the ops anyway). */
    CUDA_CHECK(cudaMemset(d_rgb, 0x3F, N * 3u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_dst, 0x3F, N * 3u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_a,   0x3E, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_b,   0x3E, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0x3D, N * sizeof(float)));

    FditLumaMaskConfig lc{}; FditColorQualConfig qc{}; FditMaskedGradeConfig gc{};
    fdit_mask_bank_default_configs(&lc, &qc, &gc);

    auto time_op_ms = [&](int32_t (*launch)(void)) -> double {
        double best = 1e9;
        for (int t = 0; t < 3; ++t) {
            auto t0 = std::chrono::steady_clock::now();
            CHECK_EQ(launch(), FDIT_STATUS_OK);
            CUDA_CHECK(cudaDeviceSynchronize());
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms < best) best = ms;
        }
        return best;
    };

    struct LumaArgs  { const float* s; float* o; int w, h; const FditLumaMaskConfig* c; };
    struct QualArgs  { const float* s; float* o; int w, h; const FditColorQualConfig* c; };
    struct AlgArgs   { const float* a; const float* b; float* o; int w, h; };
    struct GradeArgs { const float* s; float* d; int w, h; const FditMaskedGradeConfig* c; };

    static LumaArgs  la; static QualArgs qa; static AlgArgs aa; static GradeArgs ga;
    la = {d_rgb, d_out, W, H, &lc};
    qa = {d_rgb, d_out, W, H, &qc};
    aa = {d_a, d_b, d_out, W, H};
    ga = {d_rgb, d_dst, W, H, &gc};

    auto luma_launch  = []() -> int32_t { return fdit_luma_mask_f32(la.s, la.o, la.w, la.h, la.c, 0); };
    auto qual_launch  = []() -> int32_t { return fdit_color_qualifier_mask_f32(qa.s, qa.o, qa.w, qa.h, qa.c, 0); };
    auto alg_launch   = []() -> int32_t { return fdit_mask_algebra_f32(aa.a, aa.b, aa.o, aa.w, aa.h, FDIT_MASK_OP_UNION, 1.0f, 0); };
    auto grade_launch = []() -> int32_t { return fdit_masked_grade_rgb_f32(ga.s, ga.d, nullptr, nullptr, ga.w, ga.h, ga.c, 0); };

    /* Warm up ONCE before asserting anything about memory/timing. */
    CHECK_EQ(luma_launch(), FDIT_STATUS_OK);
    CHECK_EQ(qual_launch(), FDIT_STATUS_OK);
    CHECK_EQ(alg_launch(), FDIT_STATUS_OK);
    CHECK_EQ(grade_launch(), FDIT_STATUS_OK);
    CUDA_CHECK(cudaDeviceSynchronize());

    double ms_luma  = time_op_ms(luma_launch);
    double ms_qual  = time_op_ms(qual_launch);
    double ms_alg   = time_op_ms(alg_launch);
    double ms_grade = time_op_ms(grade_launch);

    std::printf("latency @26MP: luma=%.3fms qual=%.3fms algebra=%.3fms grade=%.3fms\n",
                ms_luma, ms_qual, ms_alg, ms_grade);
    CHECK(ms_luma  < 4.0);
    CHECK(ms_qual  < 4.0);
    CHECK(ms_alg   < 4.0);
    CHECK(ms_grade < 4.0);

    /* 3-cycle zero-byte VRAM leak check: free memory must not drift. */
    size_t free_before = 0, free_after = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    for (int cycle = 0; cycle < 3; ++cycle) {
        CHECK_EQ(luma_launch(), FDIT_STATUS_OK);
        CHECK_EQ(qual_launch(), FDIT_STATUS_OK);
        CHECK_EQ(alg_launch(), FDIT_STATUS_OK);
        CHECK_EQ(grade_launch(), FDIT_STATUS_OK);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total));

    std::printf("vram: before=%zu after=%zu delta=%lld\n", free_before, free_after,
                (long long)((long long)free_before - (long long)free_after));
    CHECK_EQ((long long)free_after - (long long)free_before, 0LL);   /* delta == 0 */

    CUDA_CHECK(cudaFree(d_rgb)); CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_a));   CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_out));
}

/* ------------------------------------------------------------------------*/
int main() {
    test_defaults_and_null_safety();
    test_error_codes_and_overlap();
    test_luma_parity();
    test_qualifier_parity();
    test_oklab_white_roundtrip();
    test_algebra_parity();
    test_grade_parity_and_zero_ulp();
    test_nan_handling();
    test_cuda_graph_capture_replay();
    test_latency_and_vram_leak();

    if (g_failures == 0) {
        std::printf("test_mask_bank: ALL PASS\n");
        return 0;
    }
    std::printf("test_mask_bank: %d FAILURE(S)\n", g_failures);
    return 1;
}
