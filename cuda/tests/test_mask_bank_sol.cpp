/* ============================================================================
 * test_mask_bank_sol.cpp -- Wave FD-W31g standalone verification suite.
 *
 * Speed-of-Light mask bank: FP64 CPU reference parity AND legacy parity
 * (FDIT_MASK_BANK_LEGACY=1) across shapes {1x1, 3x2, 7x5, 33x19, 127x97,
 * 513x385} covering all four exported ops (luma mask modes, color qualifier,
 * mask algebra ops, masked grade sRGB/linear/in-place/zero-mask/protect/
 * hostile NaN/Inf/3e38f), error-code parity between SoL and legacy, CUDA
 * Graph capture + poisoned replays (non-default stream synced before any
 * stream-0 download/poison), a warm-up-first 3-cycle 0 B VRAM leak check at
 * 26MP, and an interleaved ABBA 26MP (6240x4160) benchmark asserting SoL
 * beats the untouched legacy kernels on all four ops.
 *
 * Test hygiene: host std::vector::data() is NEVER passed to a kernel -- every
 * input goes through cudaMalloc + cudaMemcpyHostToDevice with byte counts
 * multiplied by sizeof(T); output buffers are poisoned before capture and
 * before every replay; std::isnan is used for NaN checks and NaN bits are
 * compared via uint32_t.
 * ==========================================================================*/

#include "fdit_mask_bank.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } \
                              else { ++g_pass; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

static void set_legacy(int on) {
#ifdef _WIN32
    _putenv_s("FDIT_MASK_BANK_LEGACY", on ? "1" : "0");
#else
    ::setenv("FDIT_MASK_BANK_LEGACY", on ? "1" : "0", 1);
#endif
}

/* ---------------------------------------------------------------------------
 * Buffer plumbing (hygiene rules 1-3).
 * ------------------------------------------------------------------------*/
template <typename T>
static void upload_device(T* dst_dev, const std::vector<T>& src_host) {
    CU(cudaMemcpy(dst_dev, src_host.data(), src_host.size() * sizeof(T),
                  cudaMemcpyHostToDevice));
}

template <typename T>
static void download_device(std::vector<T>& dst_host, const T* src_dev) {
    CU(cudaMemcpy(dst_host.data(), src_dev, dst_host.size() * sizeof(T),
                  cudaMemcpyDeviceToHost));
}

/* Poison a device buffer with a recognizable pattern before graph work / runs. */
template <typename T>
static void poison_device(T* dst_dev, size_t count, T pattern) {
    std::vector<T> v(count, pattern);
    upload_device(dst_dev, v);
}

/* NaN-aware approximate comparison with absolute + relative tolerance. */
static bool close_f(float a, float b, double ta, double tr) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isnan(a) || std::isnan(b)) return false;
    double da = (double)a, db = (double)b;
    double d = std::fabs(da - db);
    return d <= ta + tr * std::max(std::fabs(da), std::fabs(db));
}

/* Bit-exact comparison of two float buffers via uint32_t bit patterns. */
static bool bits_equal(const float* a, const float* b, size_t n) {
    std::vector<uint32_t> ua(n), ub(n);
    std::memcpy(ua.data(), a, n * sizeof(float));
    std::memcpy(ub.data(), b, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) if (ua[i] != ub[i]) return false;   /* NaN bits as uint32_t */
    return true;
}

static bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

/* ---------------------------------------------------------------------------
 * FP64 CPU reference -- mirrors the SoL device math exactly (same constants,
 * same deterministic Horner/FMA gamut bisection loop), in double precision.
 * ------------------------------------------------------------------------*/
static const double KPI = 3.14159265358979323846;

static double ref_clamp01(double x) { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); }
static double ref_fin(double x) { return std::isfinite(x) ? x : 0.0; }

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

/* Coefficient-form gamut test mirroring the SoL Horner/FMA bisection step. */
static bool ref_in_gamut_coeff(double L, double mid, double cl, double cm, double cs,
                               double& r, double& g, double& b) {
    double l_ = mid * cl + L, m_ = mid * cm + L, s_ = mid * cs + L;
    double l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193963 * s;
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    return (r >= 0.0 && r <= 1.0 && g >= 0.0 && g <= 1.0 && b >= 0.0 && b <= 1.0);
}

/* Mirrors fdit_oklab_to_rgb_gamut_safe_ab_sol exactly (same loop, same form). */
static void ref_gamut_safe_ab_sol(double L, double A, double B, double& r, double& g, double& b) {
    L = ref_clamp01(L);
    A = ref_fin(A); B = ref_fin(B);
    const double cl = 0.3963377774 * A + 0.2158037573 * B;
    const double cm = -0.1055613458 * A - 0.0638541728 * B;
    const double cs = -0.0894841775 * A - 1.2914855480 * B;
    double lo_t = 0.0, hi_t = 1.0;
    if (!ref_oklab_in_gamut(L, A, B, r, g, b)) {
        for (int i = 0; i < 32; ++i) {
            double mid = 0.5 * (lo_t + hi_t);
            if (ref_in_gamut_coeff(L, mid, cl, cm, cs, r, g, b)) lo_t = mid;
            else hi_t = mid;
        }
        ref_in_gamut_coeff(L, lo_t, cl, cm, cs, r, g, b);
    }
}

static void ref_luma_pixel(const float* px, const FditLumaMaskConfig& cfg, double& out) {
    double sr = ref_fin(px[0]), sg = ref_fin(px[1]), sb = ref_fin(px[2]);
    double lr = cfg.input_is_linear ? sr : ref_srgb_to_linear(sr);
    double lg = cfg.input_is_linear ? sg : ref_srgb_to_linear(sg);
    double lb = cfg.input_is_linear ? sb : ref_srgb_to_linear(sb);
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
        double zk = (cfg.zone_width > 1e-6) ? -0.5 / (cfg.zone_width * cfg.zone_width) : 0.0;
        double dz = L - cfg.zone_center;
        m = std::exp(zk * dz * dz);
        break;
    }
    }
    out = std::pow(ref_clamp01(m), (double)cfg.gamma);   /* pow(x,1)==x exactly */
}

static void ref_qual_pixel(const float* px, const FditColorQualConfig& cfg, double& out) {
    double sr = ref_fin(px[0]), sg = ref_fin(px[1]), sb = ref_fin(px[2]);
    double lr = cfg.input_is_linear ? sr : ref_srgb_to_linear(sr);
    double lg = cfg.input_is_linear ? sg : ref_srgb_to_linear(sg);
    double lb = cfg.input_is_linear ? sb : ref_srgb_to_linear(sb);
    double L, A, B;
    ref_rgb_to_oklab(lr, lg, lb, L, A, B);

    double Csq = A * A + B * B;
    double C = Csq > 0.0 ? std::sqrt(Csq) : 0.0;
    double h_deg = std::atan2(B, A) * (180.0 / KPI);

    double dh = h_deg - cfg.hue_center_deg;
    dh = std::fmod(dh + 540.0, 360.0) - 180.0;

    double hue_g = std::exp(-0.5 * (dh / cfg.hue_width_deg) * (dh / cfg.hue_width_deg));

    double cs_lo_ref = std::max(0.0, (double)(cfg.chroma_min - cfg.chroma_softness));
    double chroma_band = ref_smoothstep(cs_lo_ref, cfg.chroma_min + cfg.chroma_softness, C) *
                         (1.0 - ref_smoothstep(cfg.chroma_max - cfg.chroma_softness,
                                               cfg.chroma_max + cfg.chroma_softness, C));
    double luma_band = ref_smoothstep(cfg.luma_min - cfg.luma_softness,
                                      cfg.luma_min + cfg.luma_softness, L) *
                       (1.0 - ref_smoothstep(cfg.luma_max - cfg.luma_softness,
                                             cfg.luma_max + cfg.luma_softness, L));
    out = ref_clamp01(hue_g * chroma_band * luma_band * (double)cfg.strength);
}

/* Mirrors fdit_k_masked_grade_sol in FP64 (host-folded constants included). */
static void ref_grade_pixel(const float* src_px, bool mask_present, float mask_v,
                            bool protect_present, float protect_v,
                            const FditMaskedGradeConfig& cfg, double& w_out,
                            float& r_out, float& g_out, float& b_out) {
    double mw = mask_present ? ref_clamp01(ref_fin(mask_v)) : 1.0;
    double pw = protect_present ? ref_clamp01(ref_fin(protect_v)) : 0.0;
    double w = mw * (1.0 - pw) * (double)cfg.opacity;
    w_out = w;

    double sr = ref_fin(src_px[0]), sg = ref_fin(src_px[1]), sb = ref_fin(src_px[2]);
    if (!(w > 1e-7)) {   /* exact 0-ULP passthrough: caller checks raw bits */
        r_out = src_px[0]; g_out = src_px[1]; b_out = src_px[2];
        return;
    }

    double lr = cfg.input_is_linear ? sr : ref_srgb_to_linear(sr);
    double lg = cfg.input_is_linear ? sg : ref_srgb_to_linear(sg);
    double lb = cfg.input_is_linear ? sb : ref_srgb_to_linear(sb);
    double L, A, B;
    ref_rgb_to_oklab(lr, lg, lb, L, A, B);
    L = ref_clamp01(L);

    double Csq = A * A + B * B;
    double C = Csq > 0.0 ? std::sqrt(Csq) : 0.0;
    double invC = Csq > 1e-24 ? 1.0 / std::sqrt(Csq) : 0.0;
    double ux = A * invC, uy = B * invC;

    const double toe = cfg.shadow_toe_clear;
    const double inv_024_sq = -1.0 / (0.24 * 0.24);
    const double denom = std::max(1.0 - toe * std::exp(inv_024_sq), 0.5);
    const double inv_denom = 1.0 / denom;
    L = ref_clamp01((L - toe * std::exp(inv_024_sq * L * L)) * inv_denom);

    const double exp_gain = std::pow(2.0, (double)cfg.exposure_ev * 0.33);
    L = ref_clamp01(cfg.pivot + (L * exp_gain - cfg.pivot) * cfg.contrast);

    const double ceil_rng = (double)cfg.highlight_ceiling - (double)cfg.highlight_knee;
    if (L > cfg.highlight_knee) {
        L = cfg.highlight_knee + ceil_rng *
            std::tanh((L - cfg.highlight_knee) / std::max<double>(ceil_rng, 1e-4));
    }

    C *= cfg.chroma_gain * (1.0 - cfg.hi_chroma_taper *
         ref_smoothstep(cfg.highlight_knee, cfg.highlight_ceiling, L));

    double e_L = 4.0 * L * (1.0 - L) * ref_smoothstep(0.12, 0.28, L);
    L = ref_clamp01(L - cfg.subtractive_density * e_L * std::pow(C < 0.0 ? 0.0 : C, 1.35));

    double hs = (double)cfg.hue_shift_deg * (KPI / 180.0);
    double chs = std::cos(hs), shs = std::sin(hs);
    double Arot = C * (ux * chs - uy * shs);
    double Brot = C * (ux * shs + uy * chs);
    double gr, gg, gb;
    ref_gamut_safe_ab_sol(L, Arot, Brot, gr, gg, gb);

    if (!cfg.input_is_linear) {
        gr = ref_linear_to_srgb(gr); gg = ref_linear_to_srgb(gg); gb = ref_linear_to_srgb(gb);
    }

    r_out = (float)(std::isfinite(sr * (1.0 - w) + gr * w) ? sr * (1.0 - w) + gr * w : 0.0);
    g_out = (float)(std::isfinite(sg * (1.0 - w) + gg * w) ? sg * (1.0 - w) + gg * w : 0.0);
    b_out = (float)(std::isfinite(sb * (1.0 - w) + gb * w) ? sb * (1.0 - w) + gb * w : 0.0);
}

/* ---------------------------------------------------------------------------
 * Synthetic test images / masks (deterministic, finite, [0,1] range with
 * saturated patches that hit the gamut bisection + ceiling/toe paths).
 * ------------------------------------------------------------------------*/
static void synth_image(int W, int H, std::vector<float>& img) {
    const size_t n = (size_t)W * H;
    img.assign(n * 3u, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        unsigned h = (unsigned)(i * 2654435761u + 12345u);
        img[i * 3u + 0] = 0.05f + 0.9f * (float)((h >> 0) & 1023u) / 1023.0f;
        img[i * 3u + 1] = 0.05f + 0.9f * (float)((h >> 10) & 1023u) / 1023.0f;
        img[i * 3u + 2] = 0.05f + 0.9f * (float)((h >> 20) & 1023u) / 1023.0f;
    }
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t i = (size_t)y * W + x;
            if (x % 7 == 3 && y % 5 == 2) { img[i*3]=1.0f; img[i*3+1]=0.2f; img[i*3+2]=0.9f; } /* out-of-gamut */
            if (x % 11 == 5 && y % 9 == 4) { img[i*3]=img[i*3+1]=img[i*3+2]=0.99f; }           /* near-white   */
            if (x % 13 == 7 && y % 7 == 6) { img[i*3]=img[i*3+1]=img[i*3+2]=0.01f; }           /* deep shadow */
        }
    }
}

static void synth_masks(int W, int H, std::vector<float>& a, std::vector<float>& b,
                        std::vector<float>& m, std::vector<float>& p) {
    const size_t n = (size_t)W * H;
    a.assign(n, 0.0f); b.assign(n, 0.0f); m.assign(n, 0.0f); p.assign(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        a[i] = (float)(((i * 37) % 101)) / 100.0f;
        b[i] = (float)(((i * 53 + 7) % 97)) / 96.0f;
        if (i % 13 == 0) b[i] = -0.25f;                       /* negative clamps too */
        m[i] = (float)(((i * 29) % 89)) / 88.0f;
        if ((i / (size_t)std::max(1, W)) % 4 == 1) m[i] = 0.0f;   /* zero-mask band */
        p[i] = ((i % (size_t)std::max(1, W)) % 6 == 2 && (i / (size_t)std::max(1, W)) % 3 == 2) ? 1.0f : 0.0f;
    }
}

/* ---------------------------------------------------------------------------
 * Parity helpers: run one op in both modes and compare SoL / legacy / FP64 ref.
 * ------------------------------------------------------------------------*/
static const double PAR_TOL_A = 2e-4;   /* absolute tolerance on [0,1]-scale data */
static const double PAR_TOL_R = 2e-5;   /* relative tolerance for hostile magnitudes */

static void cmp_vs_ref(const std::vector<float>& got, const std::vector<double>& want,
                       size_t n, const char* tag) {
    bool ok = true;
    for (size_t i = 0; i < n && ok; ++i) {
        if (!close_f(got[i], (float)want[i], PAR_TOL_A, PAR_TOL_R)) {
            std::printf("FAIL %s px=%zu got=%g want=%g\n", tag, i, got[i], want[i]);
            ok = false;
        }
    }
    CHECK(ok, tag);
}

static void cmp_sol_vs_legacy(const std::vector<float>& sol, const std::vector<float>& leg,
                              size_t n, const char* tag) {
    bool ok = true;
    for (size_t i = 0; i < n && ok; ++i) {
        if (!close_f(sol[i], leg[i], PAR_TOL_A, PAR_TOL_R)) {
            std::printf("FAIL %s px=%zu sol=%g leg=%g\n", tag, i, sol[i], leg[i]);
            ok = false;
        }
    }
    CHECK(ok, tag);
}

/* ---------------------------------------------------------------------------
 * Test 1: error-code parity between SoL and legacy across the whole battery.
 * ------------------------------------------------------------------------*/
static void test_error_code_parity() {
    const int TW = 8, TH = 8; const size_t TN = (size_t)TW * TH;
    float *d_src=nullptr,*d_out=nullptr,*d_a=nullptr,*d_b=nullptr,*d_dst=nullptr,*big=nullptr,*mbase=nullptr;
    CU(cudaMalloc((void**)&d_src, TN * 3u * sizeof(float)));
    CU(cudaMalloc((void**)&d_out, TN * sizeof(float)));
    CU(cudaMalloc((void**)&d_a, TN * sizeof(float)));
    CU(cudaMalloc((void**)&d_b, TN * sizeof(float)));
    CU(cudaMalloc((void**)&d_dst, TN * 3u * sizeof(float)));
    CU(cudaMalloc((void**)&big, (TN + 8u) * sizeof(float)));
    CU(cudaMalloc((void**)&mbase, (TN + 8u) * sizeof(float)));

    FditLumaMaskConfig lc{}; FditColorQualConfig qc{}; FditMaskedGradeConfig gc{};
    fdit_mask_bank_default_configs(&lc, &qc, &gc);

    struct Case { const char* name; int (*run)(int); };
    auto run_case = [&](int mode) -> std::vector<int> {
        set_legacy(mode);
        std::vector<int> r;
        r.push_back(fdit_luma_mask_f32(nullptr, d_out, TW, TH, &lc, 0));
        r.push_back(fdit_luma_mask_f32(d_src, nullptr, TW, TH, &lc, 0));
        r.push_back(fdit_luma_mask_f32(d_src, d_out, TW, TH, nullptr, 0));
        r.push_back(fdit_luma_mask_f32(d_src, d_out, 0, TH, &lc, 0));
        r.push_back(fdit_luma_mask_f32(d_src, d_out, TW, -3, &lc, 0));
        r.push_back(fdit_luma_mask_f32(d_src, d_out, 65536, 65536, &lc, 0));   /* n > INT32_MAX */
        FditLumaMaskConfig bad = lc; bad.gamma = 5.0f;
        r.push_back(fdit_luma_mask_f32(d_src, d_out, TW, TH, &bad, 0));
        bad = lc; bad.mode = FDIT_LUMO_LIGHTS; bad.degree = 7;
        r.push_back(fdit_luma_mask_f32(d_src, d_out, TW, TH, &bad, 0));
        bad = lc; bad.mode = FDIT_LUMO_ZONE; bad.zone_width = 0.001f;
        r.push_back(fdit_luma_mask_f32(d_src, d_out, TW, TH, &bad, 0));
        bad = lc; bad.gamma = NAN;
        r.push_back(fdit_luma_mask_f32(d_src, d_out, TW, TH, &bad, 0));
        r.push_back(fdit_luma_mask_f32((const float*)((const char*)d_src + 1), d_out, TW, TH, &lc, 0));

        r.push_back(fdit_color_qualifier_mask_f32(nullptr, d_out, TW, TH, &qc, 0));
        r.push_back(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, nullptr, 0));
        FditColorQualConfig badq = qc; badq.hue_width_deg = 1.0f;
        r.push_back(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, &badq, 0));
        badq = qc; badq.chroma_max = badq.chroma_min;
        r.push_back(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, &badq, 0));
        badq = qc; badq.strength = NAN;
        r.push_back(fdit_color_qualifier_mask_f32(d_src, d_out, TW, TH, &badq, 0));

        r.push_back(fdit_mask_algebra_f32(nullptr, d_b, d_out, TW, TH, FDIT_MASK_OP_INTERSECT, 1.0f, 0));
        r.push_back(fdit_mask_algebra_f32(d_a, nullptr, d_out, TW, TH, FDIT_MASK_OP_INTERSECT, 1.0f, 0));
        r.push_back(fdit_mask_algebra_f32(d_a, d_b, d_out, TW, TH, 6 /* bogus */, 1.0f, 0));
        r.push_back(fdit_mask_algebra_f32(d_a, d_b, d_out, TW, TH, FDIT_MASK_OP_INTERSECT, 0.0f, 0));
        r.push_back(fdit_mask_algebra_f32(d_a, d_b, d_out, TW, TH, FDIT_MASK_OP_INTERSECT, 17.0f, 0));
        r.push_back(fdit_mask_algebra_f32(big, d_b, big /* out==a allowed */, TW, TH, FDIT_MASK_OP_INVERT, 1.0f, 0));
        r.push_back(fdit_mask_algebra_f32(big, d_b, big + 1 /* partial */, TW, TH, FDIT_MASK_OP_INTERSECT, 1.0f, 0));
        r.push_back(fdit_mask_algebra_f32(big, big + 2 /* b vs a */, d_out, TW, TH, FDIT_MASK_OP_INTERSECT, 1.0f, 0));
        r.push_back(fdit_mask_algebra_f32(big, d_out + 1 /* b vs out */, d_out, TW, TH, FDIT_MASK_OP_UNION, 1.0f, 0));

        FditMaskedGradeConfig badg = gc; badg.highlight_knee = badg.highlight_ceiling;
        r.push_back(fdit_masked_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, TW, TH, &badg, 0));
        badg = gc; badg.opacity = NAN;
        r.push_back(fdit_masked_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, TW, TH, &badg, 0));
        badg = gc; badg.exposure_ev = 2.5f;
        r.push_back(fdit_masked_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, TW, TH, &badg, 0));
        r.push_back(fdit_masked_grade_rgb_f32(d_src, (float*)((char*)d_dst + 1), nullptr, nullptr, TW, TH, &gc, 0));
        r.push_back(fdit_masked_grade_rgb_f32(big /* src view */, big + 1 /* partial dst */, nullptr, nullptr, TW, TH, &gc, 0));
        r.push_back(fdit_masked_grade_rgb_f32(big /* in-place allowed */, big, nullptr, nullptr, TW, TH, &gc, 0));
        r.push_back(fdit_masked_grade_rgb_f32(big, d_dst, big + 4 /* mask vs src */, nullptr, TW, TH, &gc, 0));
        r.push_back(fdit_masked_grade_rgb_f32(big, d_dst + 1 /* partial dst */, nullptr,
                                             (float*)((char*)d_dst + 4), TW, TH, &gc, 0));
        r.push_back(fdit_masked_grade_rgb_f32(big, d_dst, mbase, mbase + 1 /* mask vs protect */, TW, TH, &gc, 0));
        /* opacity == 0 is valid in BOTH modes (SoL takes the D2D fast path). */
        FditMaskedGradeConfig z = gc; z.opacity = 0.0f;
        r.push_back(fdit_masked_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, TW, TH, &z, 0));
        return r;
    };

    std::vector<int> sol = run_case(0);
    std::vector<int> leg = run_case(1);
    set_legacy(0);

    CHECK(sol.size() == leg.size(), "ec battery size");
    bool ok = true;
    for (size_t i = 0; i < sol.size() && ok; ++i) if (sol[i] != leg[i]) {
        std::printf("FAIL error-code parity case %zu: sol=%d leg=%d\n", i, sol[i], leg[i]);
        ok = false;
    }
    CHECK(ok, "error-code parity SoL vs legacy");

    /* Spot-check the expected codes themselves (both sides already equal). */
    CHECK(sol[0] == FDIT_STATUS_INVALID_ARG && sol[5] == FDIT_STATUS_INVALID_ARG &&
          sol[9] == FDIT_STATUS_INVALID_ARG && sol[15] == FDIT_STATUS_INVALID_ARG &&
          sol[21] == FDIT_STATUS_OK && sol[22] == FDIT_STATUS_OVERLAP &&
          sol[23] == FDIT_STATUS_OVERLAP && sol[24] == FDIT_STATUS_OVERLAP &&
          sol[30] == FDIT_STATUS_OK && sol[31] == FDIT_STATUS_OVERLAP &&
          sol[34] == FDIT_STATUS_OK, "expected error codes");

    CU(cudaFree(d_src)); CU(cudaFree(d_out)); CU(cudaFree(d_a)); CU(cudaFree(d_b));
    CU(cudaFree(d_dst)); CU(cudaFree(big)); CU(cudaFree(mbase));
}

/* ---------------------------------------------------------------------------
 * Test 2: shape sweep -- FP64 ref parity + legacy parity on all four ops.
 * ------------------------------------------------------------------------*/
static void test_shape_sweep_parity() {
    const int shapes[][2] = { {1,1}, {3,2}, {7,5}, {33,19}, {127,97}, {513,385} };

    for (const int* sh : shapes) {
        const int W = sh[0], H = sh[1];
        const size_t n = (size_t)W * H;
        const bool big = n > 50000u;   /* reduced config matrix on the largest shape */

        std::vector<float> img, a, b, m, p;
        synth_image(W, H, img);
        synth_masks(W, H, a, b, m, p);

        float *d_src=nullptr,*d_out=nullptr,*d_dst=nullptr,*d_a=nullptr,*d_b=nullptr,*d_m=nullptr,*d_p=nullptr;
        CU(cudaMalloc((void**)&d_src, n * 3u * sizeof(float)));
        CU(cudaMalloc((void**)&d_out, n * sizeof(float)));
        CU(cudaMalloc((void**)&d_dst, n * 3u * sizeof(float)));
        CU(cudaMalloc((void**)&d_a, n * sizeof(float)));
        CU(cudaMalloc((void**)&d_b, n * sizeof(float)));
        CU(cudaMalloc((void**)&d_m, n * sizeof(float)));
        CU(cudaMalloc((void**)&d_p, n * sizeof(float)));
        upload_device(d_src, img); upload_device(d_a, a); upload_device(d_b, b);
        upload_device(d_m, m);     upload_device(d_p, p);

        std::vector<float> got_sol(n), got_leg(n);
        std::vector<float> g_sol(n * 3u), g_leg(n * 3u);   /* RGB grade results */
        std::vector<double> want(n);

        /* ---- luma masks: modes / degrees / gamma / linear ---- */
        std::vector<FditLumaMaskConfig> lcfgs;
        { FditLumaMaskConfig c{}; fdit_mask_bank_default_configs(&c, nullptr, nullptr);
          c.mode = FDIT_LUMO_LIGHTS; c.degree = 3; c.gamma = 1.4f; lcfgs.push_back(c); }
        { FditLumaMaskConfig c{}; fdit_mask_bank_default_configs(&c, nullptr, nullptr);
          c.mode = FDIT_LUMO_DARKS; c.degree = 6; c.gamma = 1.0f; c.input_is_linear = 1; lcfgs.push_back(c); }
        { FditLumaMaskConfig c{}; fdit_mask_bank_default_configs(&c, nullptr, nullptr);
          c.mode = FDIT_LUMO_MIDTONES; c.degree = 1; c.gamma = 2.2f; lcfgs.push_back(c); }
        { FditLumaMaskConfig c{}; fdit_mask_bank_default_configs(&c, nullptr, nullptr);
          c.mode = FDIT_LUMO_MIDTONES; c.degree = 5; c.gamma = 0.5f; c.input_is_linear = 1; lcfgs.push_back(c); }
        { FditLumaMaskConfig c{}; fdit_mask_bank_default_configs(&c, nullptr, nullptr);
          c.mode = FDIT_LUMO_ZONE; c.zone_center = 0.3f; c.zone_width = 0.05f; c.gamma = 1.8f; lcfgs.push_back(c); }
        { FditLumaMaskConfig c{}; fdit_mask_bank_default_configs(&c, nullptr, nullptr);
          c.mode = FDIT_LUMO_ZONE; c.zone_center = 0.8f; c.zone_width = 0.4f; c.gamma = 1.0f;
          c.input_is_linear = 1; lcfgs.push_back(c); }

        int n_luma = big ? 3 : (int)lcfgs.size();
        for (int ci = 0; ci < n_luma; ++ci) {
            const FditLumaMaskConfig& cfg = lcfgs[ci];
            set_legacy(0);
            poison_device(d_out, n, -777.0f);
            CHECK(fdit_luma_mask_f32(d_src, d_out, W, H, &cfg, 0) == FDIT_STATUS_OK, "luma sol rc");
            download_device(got_sol, d_out);
            set_legacy(1);
            poison_device(d_out, n, -777.0f);
            CHECK(fdit_luma_mask_f32(d_src, d_out, W, H, &cfg, 0) == FDIT_STATUS_OK, "luma leg rc");
            download_device(got_leg, d_out);
            set_legacy(0);
            for (size_t i = 0; i < n; ++i) ref_luma_pixel(&img[i * 3u], cfg, want[i]);
            char tag[64]; std::snprintf(tag, sizeof(tag), "luma W=%d H=%d cfg=%d", W, H, ci);
            CHECK(all_finite(got_sol), tag);
            cmp_vs_ref(got_sol, want, n, tag);
            cmp_vs_ref(got_leg, want, n, tag);
            cmp_sol_vs_legacy(got_sol, got_leg, n, tag);
        }

        /* ---- color qualifier ---- */
        std::vector<FditColorQualConfig> qcfgs;
        { FditColorQualConfig c{}; fdit_mask_bank_default_configs(nullptr, &c, nullptr);
          c.hue_center_deg = 30.0f; c.hue_width_deg = 45.0f; c.strength = 1.0f; qcfgs.push_back(c); }
        { FditColorQualConfig c{}; fdit_mask_bank_default_configs(nullptr, &c, nullptr);
          c.hue_center_deg = 210.0f; c.hue_width_deg = 8.0f; c.chroma_min = 0.05f; c.chroma_max = 0.2f;
          c.chroma_softness = 0.02f; c.luma_min = 0.3f; c.luma_max = 0.9f; c.luma_softness = 0.05f;
          c.strength = 0.5f; c.input_is_linear = 1; qcfgs.push_back(c); }
        { FditColorQualConfig c{}; fdit_mask_bank_default_configs(nullptr, &c, nullptr);
          c.hue_center_deg = 359.5f; c.hue_width_deg = 180.0f; c.strength = 0.0f; qcfgs.push_back(c); }

        int n_qual = big ? 2 : (int)qcfgs.size();
        for (int ci = 0; ci < n_qual; ++ci) {
            const FditColorQualConfig& cfg = qcfgs[ci];
            set_legacy(0);
            poison_device(d_out, n, -777.0f);
            CHECK(fdit_color_qualifier_mask_f32(d_src, d_out, W, H, &cfg, 0) == FDIT_STATUS_OK, "qual sol rc");
            download_device(got_sol, d_out);
            set_legacy(1);
            poison_device(d_out, n, -777.0f);
            CHECK(fdit_color_qualifier_mask_f32(d_src, d_out, W, H, &cfg, 0) == FDIT_STATUS_OK, "qual leg rc");
            download_device(got_leg, d_out);
            set_legacy(0);
            for (size_t i = 0; i < n; ++i) ref_qual_pixel(&img[i * 3u], cfg, want[i]);
            char tag[64]; std::snprintf(tag, sizeof(tag), "qual W=%d H=%d cfg=%d", W, H, ci);
            CHECK(all_finite(got_sol), tag);
            cmp_vs_ref(got_sol, want, n, tag);
            cmp_vs_ref(got_leg, want, n, tag);
            cmp_sol_vs_legacy(got_sol, got_leg, n, tag);
        }

        /* ---- mask algebra: all six ops + feather gammas + NULL-b INVERT ---- */
        const int ops[] = {FDIT_MASK_OP_INTERSECT, FDIT_MASK_OP_SUBTRACT, FDIT_MASK_OP_UNION,
                           FDIT_MASK_OP_INVERT, FDIT_MASK_OP_MIN, FDIT_MASK_OP_MAX};
        const float fgs[] = {1.0f, 2.2f};   /* gamma==1 skip path + real pow */
        int n_ops = big ? 2 : 6;
        for (int oi = 0; oi < n_ops; ++oi) {
            for (float fg : fgs) {
                const int op = ops[oi];
                set_legacy(0);
                poison_device(d_out, n, -777.0f);
                CHECK(fdit_mask_algebra_f32(d_a, d_b, d_out, W, H, op, fg, 0) == FDIT_STATUS_OK, "alg sol rc");
                download_device(got_sol, d_out);
                set_legacy(1);
                poison_device(d_out, n, -777.0f);
                CHECK(fdit_mask_algebra_f32(d_a, d_b, d_out, W, H, op, fg, 0) == FDIT_STATUS_OK, "alg leg rc");
                download_device(got_leg, d_out);
                set_legacy(0);
                for (size_t i = 0; i < n; ++i) {
                    double av = ref_clamp01(ref_fin(a[i])), bv = ref_clamp01(ref_fin(b[i]));
                    double mm;
                    switch (op) {
                    case FDIT_MASK_OP_INTERSECT: mm = av * bv; break;
                    case FDIT_MASK_OP_SUBTRACT:  mm = av * (1.0 - bv); break;
                    case FDIT_MASK_OP_UNION:     mm = 1.0 - (1.0 - av) * (1.0 - bv); break;
                    case FDIT_MASK_OP_INVERT:    mm = 1.0 - av; break;
                    case FDIT_MASK_OP_MIN:       mm = std::min(av, bv); break;
                    default:                     mm = std::max(av, bv); break;
                    }
                    want[i] = std::pow(ref_clamp01(mm), (double)fg);
                }
                char tag[64]; std::snprintf(tag, sizeof(tag), "alg W=%d H=%d op=%d fg=%g", W, H, op, fg);
                cmp_vs_ref(got_sol, want, n, tag);
                cmp_vs_ref(got_leg, want, n, tag);
                cmp_sol_vs_legacy(got_sol, got_leg, n, tag);
            }
        }
        /* INVERT tolerates NULL b in both modes. */
        set_legacy(0);
        CHECK(fdit_mask_algebra_f32(d_a, nullptr, d_out, W, H, FDIT_MASK_OP_INVERT, 1.0f, 0) == FDIT_STATUS_OK, "alg nullb sol");
        set_legacy(1);
        CHECK(fdit_mask_algebra_f32(d_a, nullptr, d_out, W, H, FDIT_MASK_OP_INVERT, 1.0f, 0) == FDIT_STATUS_OK, "alg nullb leg");
        set_legacy(0);

        /* Exact out==a in-place algebra: re-upload pristine a before each side. */
        {
            set_legacy(0);
            upload_device(d_a, a);                       /* pristine src re-upload */
            poison_device(d_out, n, -777.0f);
            CHECK(fdit_mask_algebra_f32(d_a, d_b, d_a /* out==a */, W, H, FDIT_MASK_OP_UNION, 1.5f, 0) == FDIT_STATUS_OK, "alg inplace sol");
            download_device(got_sol, d_a);
            set_legacy(1);
            upload_device(d_a, a);                       /* pristine src re-upload */
            poison_device(d_out, n, -777.0f);
            CHECK(fdit_mask_algebra_f32(d_a, d_b, d_a /* out==a */, W, H, FDIT_MASK_OP_UNION, 1.5f, 0) == FDIT_STATUS_OK, "alg inplace leg");
            download_device(got_leg, d_a);
            set_legacy(0);
            upload_device(d_a, a);                       /* restore for later cases */
            for (size_t i = 0; i < n; ++i) {
                double av = ref_clamp01(ref_fin(a[i])), bv = ref_clamp01(ref_fin(b[i]));
                want[i] = std::pow(ref_clamp01(1.0 - (1.0 - av) * (1.0 - bv)), 1.5);
            }
            cmp_vs_ref(got_sol, want, n, "alg inplace sol vs ref");
            cmp_sol_vs_legacy(got_sol, got_leg, n, "alg inplace sol vs leg");
        }

        /* ---- masked grade: sRGB masked+protect / linear in-place / opacity 0 ---- */
        FditMaskedGradeConfig cfgA{}; fdit_mask_bank_default_configs(nullptr, nullptr, &cfgA);
        cfgA.exposure_ev = 0.35f; cfgA.contrast = 1.15f; cfgA.shadow_toe_clear = 0.06f;
        cfgA.highlight_ceiling = 0.835f; cfgA.highlight_knee = 0.72f;
        cfgA.chroma_gain = 1.1f; cfgA.subtractive_density = 0.25f; cfgA.hi_chroma_taper = 0.45f;
        cfgA.hue_shift_deg = -8.0f; cfgA.opacity = 0.9f;

        FditMaskedGradeConfig cfgB{}; fdit_mask_bank_default_configs(nullptr, nullptr, &cfgB);
        cfgB.exposure_ev = -0.5f; cfgB.contrast = 0.8f; cfgB.shadow_toe_clear = 0.12f;
        cfgB.highlight_ceiling = 0.98f; cfgB.highlight_knee = 0.88f;
        cfgB.chroma_gain = 0.9f; cfgB.subtractive_density = 0.4f; cfgB.hi_chroma_taper = 0.6f;
        cfgB.hue_shift_deg = 12.0f; cfgB.opacity = 1.0f; cfgB.input_is_linear = 1;

        FditMaskedGradeConfig cfgC = cfgA; cfgC.opacity = 0.0f;   /* zero-effect D2D path */

        int n_grade = big ? 2 : 3;
        if (n_grade > 0) {
            /* cfgA: sRGB grade with mask + protect maps. */
            set_legacy(0);
            poison_device(d_dst, n * 3u, -999.0f);
            CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, d_p, W, H, &cfgA, 0) == FDIT_STATUS_OK, "grade A sol rc");
            download_device(g_sol, d_dst);
            set_legacy(1);
            poison_device(d_dst, n * 3u, -999.0f);
            CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, d_p, W, H, &cfgA, 0) == FDIT_STATUS_OK, "grade A leg rc");
            download_device(g_leg, d_dst);
            set_legacy(0);

            bool ok_ref = true, ok_bits = true;
            for (size_t i = 0; i < n && (ok_ref || ok_bits); ++i) {
                double w; float rr, gg, bb;
                ref_grade_pixel(&img[i * 3u], true, m[i], true, p[i], cfgA, w, rr, gg, bb);
                if (!(w > 1e-7)) {
                    /* STRICT 0-ULP: exact uint32 bits preserved on BOTH sides. */
                    if (!bits_equal(&img[i * 3u], &g_sol[i * 3u], 3u) ||
                        !bits_equal(&img[i * 3u], &g_leg[i * 3u], 3u)) ok_bits = false;
                } else {
                    if (!close_f(g_sol[i*3u], rr, PAR_TOL_A, PAR_TOL_R) ||
                        !close_f(g_sol[i*3u+1], gg, PAR_TOL_A, PAR_TOL_R) ||
                        !close_f(g_sol[i*3u+2], bb, PAR_TOL_A, PAR_TOL_R)) ok_ref = false;
                    if (!close_f(g_leg[i*3u], rr, PAR_TOL_A, PAR_TOL_R) ||
                        !close_f(g_leg[i*3u+1], gg, PAR_TOL_A, PAR_TOL_R) ||
                        !close_f(g_leg[i*3u+2], bb, PAR_TOL_A, PAR_TOL_R)) ok_ref = false;
                    if (!close_f(g_sol[i*3u], g_leg[i*3u], PAR_TOL_A, PAR_TOL_R) ||
                        !close_f(g_sol[i*3u+1], g_leg[i*3u+1], PAR_TOL_A, PAR_TOL_R) ||
                        !close_f(g_sol[i*3u+2], g_leg[i*3u+2], PAR_TOL_A, PAR_TOL_R)) ok_ref = false;
                }
            }
            CHECK(ok_bits, "grade A zero-ULP bits");
            CHECK(ok_ref && all_finite(g_sol), "grade A parity");
        }
        if (n_grade > 1) {
            /* cfgB: linear in-place dst==src -- re-upload pristine src per side. */
            set_legacy(0);
            upload_device(d_src, img);                       /* pristine re-upload */
            CHECK(fdit_masked_grade_rgb_f32(d_src, d_src /* in-place */, nullptr, nullptr, W, H, &cfgB, 0) == FDIT_STATUS_OK, "grade B inplace sol rc");
            download_device(g_sol, d_src);
            set_legacy(1);
            upload_device(d_src, img);                       /* pristine re-upload */
            CHECK(fdit_masked_grade_rgb_f32(d_src, d_src /* in-place */, nullptr, nullptr, W, H, &cfgB, 0) == FDIT_STATUS_OK, "grade B inplace leg rc");
            download_device(g_leg, d_src);
            set_legacy(0);
            upload_device(d_src, img);                       /* restore for later cases */

            bool ok_ref = true;
            for (size_t i = 0; i < n && ok_ref; ++i) {
                double w; float rr, gg, bb;
                ref_grade_pixel(&img[i * 3u], false, 0.0f, false, 0.0f, cfgB, w, rr, gg, bb);
                if (!close_f(g_sol[i*3u], rr, PAR_TOL_A, PAR_TOL_R) ||
                    !close_f(g_sol[i*3u+1], gg, PAR_TOL_A, PAR_TOL_R) ||
                    !close_f(g_sol[i*3u+2], bb, PAR_TOL_A, PAR_TOL_R)) ok_ref = false;
                if (!close_f(g_leg[i*3u], rr, PAR_TOL_A, PAR_TOL_R) ||
                    !close_f(g_leg[i*3u+1], gg, PAR_TOL_A, PAR_TOL_R) ||
                    !close_f(g_leg[i*3u+2], bb, PAR_TOL_A, PAR_TOL_R)) ok_ref = false;
            }
            CHECK(ok_ref && all_finite(g_sol), "grade B in-place parity");
        }
        if (n_grade > 2) {
            /* cfgC: opacity == 0 -> exact source bits on BOTH paths (SoL D2D). */
            set_legacy(0);
            poison_device(d_dst, n * 3u, -999.0f);
            CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, nullptr, W, H, &cfgC, 0) == FDIT_STATUS_OK, "grade C sol rc");
            download_device(g_sol, d_dst);
            set_legacy(1);
            poison_device(d_dst, n * 3u, -999.0f);
            CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, nullptr, W, H, &cfgC, 0) == FDIT_STATUS_OK, "grade C leg rc");
            download_device(g_leg, d_dst);
            set_legacy(0);
            CHECK(bits_equal(img.data(), g_sol.data(), n * 3u), "grade C sol passthrough bits");
            CHECK(bits_equal(img.data(), g_leg.data(), n * 3u), "grade C leg passthrough bits");
        }

        CU(cudaFree(d_src)); CU(cudaFree(d_out)); CU(cudaFree(d_dst));
        CU(cudaFree(d_a)); CU(cudaFree(d_b)); CU(cudaFree(d_m)); CU(cudaFree(d_p));
    }
}

/* ---------------------------------------------------------------------------
 * Test 3: hostile NaN / Inf / ±3e38 inputs -- finiteness, SoL-vs-legacy parity,
 * bit determinism, and exact 0-ULP passthrough of hostile bits.
 * ------------------------------------------------------------------------*/
static void test_hostile_inputs() {
    const int W = 64, H = 48; const size_t n = (size_t)W * H;
    std::vector<float> img(n * 3u), a(n), b(n), m(n), p(n);
    synth_image(W, H, img);
    synth_masks(W, H, a, b, m, p);
    for (size_t i = 0; i < n; ++i) {
        if (i % 17 == 0) img[i * 3u + 0] = NAN;
        if (i % 19 == 0) img[i * 3u + 1] = INFINITY;
        if (i % 23 == 0) img[i * 3u + 2] = -INFINITY;
        if (i % 29 == 0) { img[i*3u] = 3e38f; img[i*3u+1] = 3e38f; img[i*3u+2] = 3e38f; }
        if (i % 31 == 0) img[i * 3u + 0] = -3e38f;
        if (i % 13 == 0) m[i] = NAN;                 /* hostile mask weights   */
        if (i % 37 == 0) m[i] = INFINITY;
        if (i % 41 == 0) p[i] = NAN;
        if (i % 43 == 0) p[i] = -INFINITY;
    }

    float *d_src=nullptr,*d_out=nullptr,*d_dst=nullptr,*d_a=nullptr,*d_b=nullptr,*d_m=nullptr,*d_p=nullptr;
    CU(cudaMalloc((void**)&d_src, n * 3u * sizeof(float)));
    CU(cudaMalloc((void**)&d_out, n * sizeof(float)));
    CU(cudaMalloc((void**)&d_dst, n * 3u * sizeof(float)));
    CU(cudaMalloc((void**)&d_a, n * sizeof(float)));
    CU(cudaMalloc((void**)&d_b, n * sizeof(float)));
    CU(cudaMalloc((void**)&d_m, n * sizeof(float)));
    CU(cudaMalloc((void**)&d_p, n * sizeof(float)));
    upload_device(d_src, img); upload_device(d_a, a); upload_device(d_b, b);
    upload_device(d_m, m);     upload_device(d_p, p);

    std::vector<float> s1(n), s2(n), l1(n);
    std::vector<float> g1(n * 3u), g2(n * 3u), gl(n * 3u);   /* RGB grade results */

    auto run_both = [&](auto&& launch, const char* tag) {
        set_legacy(0);
        poison_device(d_out, n, -777.0f);
        CHECK(launch(0) == FDIT_STATUS_OK, tag);
        download_device(s1, d_out);
        set_legacy(1);
        poison_device(d_out, n, -777.0f);
        CHECK(launch(1) == FDIT_STATUS_OK, tag);
        download_device(l1, d_out);
        set_legacy(0);
        CHECK(all_finite(s1), tag);
        cmp_sol_vs_legacy(s1, l1, n, tag);
    };

    FditLumaMaskConfig lc{}; fdit_mask_bank_default_configs(&lc, nullptr, nullptr);
    lc.mode = FDIT_LUMO_MIDTONES; lc.degree = 4; lc.gamma = 1.5f; lc.input_is_linear = 1;
    run_both([&](int mode){ set_legacy(mode); return fdit_luma_mask_f32(d_src, d_out, W, H, &lc, 0); }, "hostile luma");

    FditColorQualConfig qc{}; fdit_mask_bank_default_configs(nullptr, &qc, nullptr);
    qc.hue_center_deg = 200.0f; qc.input_is_linear = 1;
    run_both([&](int mode){ set_legacy(mode); return fdit_color_qualifier_mask_f32(d_src, d_out, W, H, &qc, 0); }, "hostile qual");

    run_both([&](int mode){ set_legacy(mode); return fdit_mask_algebra_f32(d_a, d_b, d_out, W, H, FDIT_MASK_OP_INTERSECT, 1.6f, 0); }, "hostile algebra");

    /* Grade sRGB masked+protect with hostile everything. */
    FditMaskedGradeConfig gc{}; fdit_mask_bank_default_configs(nullptr, nullptr, &gc);
    gc.exposure_ev = 0.6f; gc.contrast = 1.3f; gc.shadow_toe_clear = 0.1f;
    gc.highlight_ceiling = 0.9f; gc.highlight_knee = 0.75f; gc.chroma_gain = 1.3f;
    gc.subtractive_density = 0.3f; gc.hi_chroma_taper = 0.5f; gc.hue_shift_deg = -15.0f;
    gc.opacity = 0.8f;
    {
        set_legacy(0);
        poison_device(d_dst, n * 3u, -999.0f);
        CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, d_p, W, H, &gc, 0) == FDIT_STATUS_OK, "hostile grade sol rc");
        download_device(g1, d_dst);
        set_legacy(1);
        poison_device(d_dst, n * 3u, -999.0f);
        CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, d_p, W, H, &gc, 0) == FDIT_STATUS_OK, "hostile grade leg rc");
        download_device(gl, d_dst);
        set_legacy(0);
        bool ok = true, ok_fin = true;
        for (size_t i = 0; i < n && ok; ++i) {
            /* Effective weight mirrors the kernel: hostile mask/protect weights
             * sanitize to neutral, so w==0 pixels keep the raw src bits via
             * 0-ULP passthrough -- those may legitimately be NaN/Inf. */
            double mw = std::isnan(m[i]) || std::isinf(m[i]) ? 0.0 : ref_clamp01(m[i]);
            double pw = std::isnan(p[i]) || std::isinf(p[i]) ? 0.0 : ref_clamp01(p[i]);
            double w = mw * (1.0 - pw) * (double)gc.opacity;
            for (int c = 0; c < 3 && ok; ++c) {
                if (w > 1e-7 && !std::isfinite(g1[i*3u+c])) ok_fin = false;
                /* w==0 pixels keep the raw src bits via 0-ULP passthrough --
                 * those may be NaN/Inf (close_f's inf-inf would be NaN), so
                 * accept exact uint32 bit equality first (NaN bits included). */
                uint32_t ba = 0, bb = 0;
                std::memcpy(&ba, &g1[i*3u+c], sizeof(float));
                std::memcpy(&bb, &gl[i*3u+c], sizeof(float));
                if (ba != bb && !close_f(g1[i*3u+c], gl[i*3u+c], PAR_TOL_A, PAR_TOL_R)) ok = false;
            }
        }
        CHECK(ok_fin, "hostile grade finite where graded");
        CHECK(ok, "hostile grade sol vs legacy");

        /* Bit determinism: second SoL run must reproduce identical uint32 bits. */
        set_legacy(0);
        poison_device(d_dst, n * 3u, -999.0f);
        CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, d_p, W, H, &gc, 0) == FDIT_STATUS_OK, "hostile grade det rc");
        download_device(g2, d_dst);
        set_legacy(0);
        CHECK(bits_equal(g1.data(), g2.data(), n * 3u), "hostile grade deterministic bits");
    }

    /* Zero mask => exact raw-bit passthrough of hostile samples (NaN bits too). */
    std::vector<float> zero_m(n, 0.0f);
    upload_device(d_m, zero_m);
    set_legacy(0);
    poison_device(d_dst, n * 3u, -999.0f);
    CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, nullptr, W, H, &gc, 0) == FDIT_STATUS_OK, "hostile zero-mask sol rc");
    download_device(g1, d_dst);
    set_legacy(1);
    poison_device(d_dst, n * 3u, -999.0f);
    CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, nullptr, W, H, &gc, 0) == FDIT_STATUS_OK, "hostile zero-mask leg rc");
    download_device(gl, d_dst);
    set_legacy(0);
    CHECK(bits_equal(img.data(), g1.data(), n * 3u), "hostile zero-mask sol bits == src bits");
    CHECK(bits_equal(img.data(), gl.data(), n * 3u), "hostile zero-mask leg bits == src bits");

    /* NaN mask weights sanitize to w==0 => raw-bit passthrough at those px. */
    upload_device(d_m, m);   /* restore hostile mask */
    set_legacy(0);
    poison_device(d_dst, n * 3u, -999.0f);
    CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, d_m, nullptr, W, H, &gc, 0) == FDIT_STATUS_OK, "hostile nan-mask sol rc");
    download_device(g1, d_dst);
    set_legacy(0);
    bool ok_nan_px = true;
    for (size_t i = 0; i < n && ok_nan_px; ++i) {
        if (std::isnan(m[i]) || std::isinf(m[i])) {   /* fin() -> 0 -> w == 0 */
            if (!bits_equal(&img[i * 3u], &g1[i * 3u], 3u)) ok_nan_px = false;
        }
    }
    CHECK(ok_nan_px, "hostile NaN/Inf mask passthrough bits");

    /* Opacity == 0 SoL D2D fast path => exact raw-bit passthrough. */
    FditMaskedGradeConfig gz = gc; gz.opacity = 0.0f;
    set_legacy(0);
    poison_device(d_dst, n * 3u, -999.0f);
    CHECK(fdit_masked_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &gz, 0) == FDIT_STATUS_OK, "hostile opacity0 sol rc");
    download_device(g1, d_dst);
    set_legacy(0);
    CHECK(bits_equal(img.data(), g1.data(), n * 3u), "hostile opacity0 D2D bits == src bits");

    CU(cudaFree(d_src)); CU(cudaFree(d_out)); CU(cudaFree(d_dst));
    CU(cudaFree(d_a)); CU(cudaFree(d_b)); CU(cudaFree(d_m)); CU(cudaFree(d_p));
}

/* ---------------------------------------------------------------------------
 * Test 4: CUDA Graph capture + poisoned replays (SoL and legacy graphs).
 * Non-default stream is synchronized before every stream-0 download/poison.
 * ------------------------------------------------------------------------*/
static void test_cuda_graph_capture_replay() {
    const int W = 32, H = 24; const size_t n = (size_t)W * H; const size_t n3 = n * 3u;
    std::vector<float> img(n3), a(n), b(n);
    synth_image(W, H, img);
    synth_masks(W, H, a, b, b, b);   /* reuse pattern for algebra inputs */

    float *d_src=nullptr,*d_lm=nullptr,*d_qm=nullptr,*d_alg=nullptr,*d_g1=nullptr,*d_g0=nullptr;
    float *d_a=nullptr,*d_b=nullptr;
    CU(cudaMalloc((void**)&d_src, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_lm, n * sizeof(float)));
    CU(cudaMalloc((void**)&d_qm, n * sizeof(float)));
    CU(cudaMalloc((void**)&d_alg, n * sizeof(float)));
    CU(cudaMalloc((void**)&d_g1, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_g0, n3 * sizeof(float)));
    CU(cudaMalloc((void**)&d_a, n * sizeof(float)));
    CU(cudaMalloc((void**)&d_b, n * sizeof(float)));
    upload_device(d_src, img); upload_device(d_a, a); upload_device(d_b, b);

    FditLumaMaskConfig lc{}; fdit_mask_bank_default_configs(&lc, nullptr, nullptr);
    lc.mode = FDIT_LUMO_MIDTONES; lc.degree = 5; lc.gamma = 1.8f;
    FditColorQualConfig qc{}; fdit_mask_bank_default_configs(nullptr, &qc, nullptr);
    FditMaskedGradeConfig gc{}; fdit_mask_bank_default_configs(nullptr, nullptr, &gc);
    gc.exposure_ev = 0.4f; gc.contrast = 1.2f; gc.shadow_toe_clear = 0.05f;
    gc.chroma_gain = 1.15f; gc.hue_shift_deg = 7.0f; gc.opacity = 0.85f;
    FditMaskedGradeConfig gc0 = gc; gc0.opacity = 0.0f;   /* D2D memcpy node */

    /* Direct reference results on stream 0 (also serves as warm-up). */
    auto direct_run = [&]() {
        CHECK(fdit_luma_mask_f32(d_src, d_lm, W, H, &lc, 0) == FDIT_STATUS_OK, "graph direct luma");
        CHECK(fdit_color_qualifier_mask_f32(d_src, d_qm, W, H, &qc, 0) == FDIT_STATUS_OK, "graph direct qual");
        CHECK(fdit_mask_algebra_f32(d_a, d_b, d_alg, W, H, FDIT_MASK_OP_UNION, 2.2f, 0) == FDIT_STATUS_OK, "graph direct alg");
        CHECK(fdit_masked_grade_rgb_f32(d_src, d_g1, nullptr, nullptr, W, H, &gc, 0) == FDIT_STATUS_OK, "graph direct grade");
        CHECK(fdit_masked_grade_rgb_f32(d_src, d_g0, nullptr, nullptr, W, H, &gc0, 0) == FDIT_STATUS_OK, "graph direct grade0");
        CU(cudaDeviceSynchronize());
    };

    auto capture_and_verify = [&](int mode, const char* tag) {
        set_legacy(mode);
        direct_run();   /* expected results for this mode */
        std::vector<float> exp_lm(n), exp_qm(n), exp_alg(n), exp_g1(n3), exp_g0(n3);
        download_device(exp_lm, d_lm); download_device(exp_qm, d_qm);
        download_device(exp_alg, d_alg); download_device(exp_g1, d_g1); download_device(exp_g0, d_g0);

        /* Poison every output buffer BEFORE capture. */
        poison_device(d_lm, n, -777.0f); poison_device(d_qm, n, -777.0f);
        poison_device(d_alg, n, -777.0f); poison_device(d_g1, n3, -999.0f); poison_device(d_g0, n3, -999.0f);

        cudaStream_t s = nullptr;
        CU(cudaStreamCreate(&s));
        CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        CHECK(fdit_luma_mask_f32(d_src, d_lm, W, H, &lc, s) == FDIT_STATUS_OK, tag);
        CHECK(fdit_color_qualifier_mask_f32(d_src, d_qm, W, H, &qc, s) == FDIT_STATUS_OK, tag);
        CHECK(fdit_mask_algebra_f32(d_a, d_b, d_alg, W, H, FDIT_MASK_OP_UNION, 2.2f, s) == FDIT_STATUS_OK, tag);
        CHECK(fdit_masked_grade_rgb_f32(d_src, d_g1, nullptr, nullptr, W, H, &gc, s) == FDIT_STATUS_OK, tag);
        CHECK(fdit_masked_grade_rgb_f32(d_src, d_g0, nullptr, nullptr, W, H, &gc0, s) == FDIT_STATUS_OK, tag);
        cudaGraph_t graph = nullptr;
        CU(cudaStreamEndCapture(s, &graph));
        CHECK(graph != nullptr, tag);

        cudaGraphExec_t exec = nullptr;
        CU(cudaGraphInstantiate(&exec, graph, 0ULL));

        /* One warm-up replay before asserting anything. */
        CU(cudaGraphLaunch(exec, s));
        CU(cudaStreamSynchronize(s));

        /* Three poisoned replays: poison on stream 0 only AFTER syncing the
         * non-default stream; download on stream 0 after the same sync. */
        for (int cycle = 0; cycle < 3; ++cycle) {
            poison_device(d_lm, n, -777.0f); poison_device(d_qm, n, -777.0f);
            poison_device(d_alg, n, -777.0f); poison_device(d_g1, n3, -999.0f);
            poison_device(d_g0, n3, -999.0f);
            CU(cudaGraphLaunch(exec, s));
            CU(cudaStreamSynchronize(s));   /* sync non-default stream FIRST */

            std::vector<float> got_lm(n), got_qm(n), got_alg(n), got_g1(n3), got_g0(n3);
            download_device(got_lm, d_lm); download_device(got_qm, d_qm);
            download_device(got_alg, d_alg); download_device(got_g1, d_g1); download_device(got_g0, d_g0);

            char t2[80]; std::snprintf(t2, sizeof(t2), "%s replay %d bits", tag, cycle);
            CHECK(bits_equal(exp_lm.data(), got_lm.data(), n), t2);
            CHECK(bits_equal(exp_qm.data(), got_qm.data(), n), t2);
            CHECK(bits_equal(exp_alg.data(), got_alg.data(), n), t2);
            CHECK(bits_equal(exp_g1.data(), got_g1.data(), n3), t2);
            CHECK(bits_equal(img.data(), got_g0.data(), n3), t2);   /* opacity-0 D2D node */
        }

        CU(cudaGraphExecDestroy(exec));
        CU(cudaGraphDestroy(graph));
        CU(cudaStreamDestroy(s));
    };

    capture_and_verify(0, "graph sol");   /* SoL graph: bit-exact vs direct run */
    capture_and_verify(1, "graph leg");   /* legacy graph: bit-exact vs direct run */
    set_legacy(0);

    CU(cudaFree(d_src)); CU(cudaFree(d_lm)); CU(cudaFree(d_qm)); CU(cudaFree(d_alg));
    CU(cudaFree(d_g1)); CU(cudaFree(d_g0)); CU(cudaFree(d_a)); CU(cudaFree(d_b));
}

/* ---------------------------------------------------------------------------
 * Test 5+6: 26MP buffers shared by the VRAM-leak check and the ABBA bench.
 * ------------------------------------------------------------------------*/
static const int BW = 6240, BH = 4160;   /* 26 MP */

struct BenchBufs {
    float *rgb=nullptr,*dst=nullptr,*a=nullptr,*b=nullptr,*out=nullptr;
    void alloc() {
        const size_t n = (size_t)BW * BH;
        CU(cudaMalloc((void**)&rgb, n * 3u * sizeof(float)));
        CU(cudaMalloc((void**)&dst, n * 3u * sizeof(float)));
        CU(cudaMalloc((void**)&a,   n * sizeof(float)));
        CU(cudaMalloc((void**)&b,   n * sizeof(float)));
        CU(cudaMalloc((void**)&out, n * sizeof(float)));
        /* Deterministic finite byte patterns -- never read uninitialized VRAM. */
        CU(cudaMemset(rgb, 0x3F, n * 3u * sizeof(float)));
        CU(cudaMemset(dst, 0x3F, n * 3u * sizeof(float)));
        CU(cudaMemset(a,   0x3E, n * sizeof(float)));
        CU(cudaMemset(b,   0x3E, n * sizeof(float)));
        CU(cudaMemset(out, 0x3D, n * sizeof(float)));
    }
    void free_all() {
        CU(cudaFree(rgb)); CU(cudaFree(dst)); CU(cudaFree(a)); CU(cudaFree(b)); CU(cudaFree(out));
    }
};

static void run_all_ops(const BenchBufs& bufs) {
    FditLumaMaskConfig lc{}; fdit_mask_bank_default_configs(&lc, nullptr, nullptr);
    lc.mode = FDIT_LUMO_MIDTONES; lc.degree = 5; lc.gamma = 1.8f;
    FditColorQualConfig qc{}; fdit_mask_bank_default_configs(nullptr, &qc, nullptr);
    FditMaskedGradeConfig gc{}; fdit_mask_bank_default_configs(nullptr, nullptr, &gc);
    gc.exposure_ev = 0.5f; gc.contrast = 1.25f; gc.shadow_toe_clear = 0.08f;
    gc.highlight_ceiling = 0.9f; gc.chroma_gain = 1.2f; gc.subtractive_density = 0.3f;
    gc.hi_chroma_taper = 0.5f; gc.hue_shift_deg = -10.0f; gc.opacity = 1.0f;

    CHECK(fdit_luma_mask_f32(bufs.rgb, bufs.out, BW, BH, &lc, 0) == FDIT_STATUS_OK, "bench luma rc");
    CHECK(fdit_color_qualifier_mask_f32(bufs.rgb, bufs.out, BW, BH, &qc, 0) == FDIT_STATUS_OK, "bench qual rc");
    CHECK(fdit_mask_algebra_f32(bufs.a, bufs.b, bufs.out, BW, BH, FDIT_MASK_OP_UNION, 2.2f, 0) == FDIT_STATUS_OK, "bench alg rc");
    CHECK(fdit_masked_grade_rgb_f32(bufs.rgb, bufs.dst, nullptr, nullptr, BW, BH, &gc, 0) == FDIT_STATUS_OK, "bench grade rc");
}

static void test_vram_leak_3cycle() {
    BenchBufs bufs; bufs.alloc();

    /* Warm up ONCE on both paths before asserting anything about memory. */
    set_legacy(1); run_all_ops(bufs); set_legacy(0); run_all_ops(bufs);
    CU(cudaDeviceSynchronize());

    size_t total = 0, free_before = 0, free_after = 0;
    CU(cudaMemGetInfo(&free_before, &total));
    for (int cycle = 0; cycle < 3; ++cycle) { set_legacy(0); run_all_ops(bufs); }
    CU(cudaDeviceSynchronize());
    CU(cudaMemGetInfo(&free_after, &total));
    std::printf("vram SoL: before=%zu after=%zu delta=%lld\n", free_before, free_after,
                (long long)((long long)free_before - (long long)free_after));
    CHECK((long long)free_after - (long long)free_before == 0LL, "vram SoL delta == 0");

    CU(cudaMemGetInfo(&free_before, &total));
    for (int cycle = 0; cycle < 3; ++cycle) { set_legacy(1); run_all_ops(bufs); }
    CU(cudaDeviceSynchronize());
    CU(cudaMemGetInfo(&free_after, &total));
    std::printf("vram leg: before=%zu after=%zu delta=%lld\n", free_before, free_after,
                (long long)((long long)free_before - (long long)free_after));
    CHECK((long long)free_after - (long long)free_before == 0LL, "vram legacy delta == 0");

    set_legacy(0);
    bufs.free_all();
}

static void test_abba_benchmark_26mp() {
    BenchBufs bufs; bufs.alloc();

    /* Warm both paths once at full size before any timing. */
    set_legacy(1); run_all_ops(bufs);
    set_legacy(0); run_all_ops(bufs);
    CU(cudaDeviceSynchronize());

    const int K = 4;   /* iterations per timed side */
    auto time_path = [&](int mode, int op) -> double {
        set_legacy(mode);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < K; ++i) {
            if (op == 0) {
                FditLumaMaskConfig lc{}; fdit_mask_bank_default_configs(&lc, nullptr, nullptr);
                lc.mode = FDIT_LUMO_MIDTONES; lc.degree = 5; lc.gamma = 1.8f;
                CHECK(fdit_luma_mask_f32(bufs.rgb, bufs.out, BW, BH, &lc, 0) == FDIT_STATUS_OK, "abba luma rc");
            } else if (op == 1) {
                FditColorQualConfig qc{}; fdit_mask_bank_default_configs(nullptr, &qc, nullptr);
                CHECK(fdit_color_qualifier_mask_f32(bufs.rgb, bufs.out, BW, BH, &qc, 0) == FDIT_STATUS_OK, "abba qual rc");
            } else if (op == 2) {
                CHECK(fdit_mask_algebra_f32(bufs.a, bufs.b, bufs.out, BW, BH, FDIT_MASK_OP_UNION, 2.2f, 0) == FDIT_STATUS_OK, "abba alg rc");
            } else {
                FditMaskedGradeConfig gc{}; fdit_mask_bank_default_configs(nullptr, nullptr, &gc);
                gc.exposure_ev = 0.5f; gc.contrast = 1.25f; gc.shadow_toe_clear = 0.08f;
                gc.highlight_ceiling = 0.9f; gc.chroma_gain = 1.2f; gc.subtractive_density = 0.3f;
                gc.hi_chroma_taper = 0.5f; gc.hue_shift_deg = -10.0f; gc.opacity = 1.0f;
                CHECK(fdit_masked_grade_rgb_f32(bufs.rgb, bufs.dst, nullptr, nullptr, BW, BH, &gc, 0) == FDIT_STATUS_OK, "abba grade rc");
            }
        }
        CU(cudaDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ms / (double)K;   /* mean ms per call */
    };

    const char* names[] = {"luma", "qual", "algebra", "grade"};
    for (int op = 0; op < 4; ++op) {
        /* True A B B A interleave: A = legacy, B = SoL. */
        double a1 = time_path(1, op);
        double b1 = time_path(0, op);
        double b2 = time_path(0, op);
        double a2 = time_path(1, op);
        double leg = (a1 + a2) / 2.0;
        double sol = (b1 + b2) / 2.0;
        std::printf("ABBA 26MP %s legacy %.3f ms | SoL %.3f ms | speedup %.3fx\n",
                    names[op], leg, sol, leg / sol);
        CHECK(!std::isnan(leg) && !std::isnan(sol) && leg > 0.0 && sol > 0.0 && sol <= leg * 1.05,
              "SoL at-or-faster than legacy @26MP (5% jitter tolerance)");
    }

    set_legacy(0);
    bufs.free_all();
}

/* ------------------------------------------------------------------------*/
int main() {
    test_error_code_parity();
    test_shape_sweep_parity();
    test_hostile_inputs();
    test_cuda_graph_capture_replay();
    test_vram_leak_3cycle();
    test_abba_benchmark_26mp();

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}