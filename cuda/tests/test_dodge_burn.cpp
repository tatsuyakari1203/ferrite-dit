/* Ferrite-DiT Wave FD-W21d — standalone C++17 test for fdit_dodge_burn. */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_dodge_burn.h"

#define CHECK_CUDA(x)                                                          \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

static int g_failures = 0;
#define EXPECT(cond, msg)                                                      \
    do {                                                                       \
        if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_failures; } \
    } while (0)

struct DevBuf {
    float* p = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t b) : bytes(b) { CHECK_CUDA(cudaMalloc(&p, bytes)); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

static void upload(float* dev, const std::vector<float>& h) { CHECK_CUDA(cudaMemcpy(dev, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice)); }

/* ---- FP64 CPU reference mirroring the device pipeline exactly ---- */
static double ref_cbrt(double x) { return (x >= 0.0) ? std::cbrt(x) : -std::cbrt(-x); }

static void ref_rgb_to_oklab(double r, double g, double b, double& L, double& a, double& bb) {
    double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    double lc = ref_cbrt(l), mc = ref_cbrt(m), sc = ref_cbrt(s);
    L = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
    a = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
    bb = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
}

static void ref_oklab_to_rgb(double L, double a, double bb, double& r, double& g, double& bl) {
    double lc = L + 0.3963377774 * a + 0.2158037573 * bb;
    double mc = L - 0.1055613458 * a - 0.0638541728 * bb;
    double sc = L - 0.0894841775 * a - 1.2914855480 * bb;
    double l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

/* Gamut membership with the standard OKLab blue-edge concavity tolerance [-1e-6, 1+1e-6]: mirrors the device check exactly. */
static bool ref_in_gamut(double r, double g, double b) {
    return std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && r >= -1e-6 && g >= -1e-6 && b >= -1e-6 &&
           r <= 1.0 + 1e-6 && g <= 1.0 + 1e-6 && b <= 1.0 + 1e-6;
}

static double ref_srgb_to_lin(double u) {
    u = std::max(u, 0.0);
    return (u <= 0.04045) ? u / 12.92 : std::pow((u + 0.055) / 1.055, 2.4);
}

static double ref_lin_to_srgb(double u) {
    u = std::max(u, 0.0);
    return (u <= 0.0031308) ? 12.92 * u : 1.055 * std::pow(u, 1.0 / 2.4) - 0.055;
}

static double ref_smoothstep(double e0, double e1, double x) {
    double t = std::min(std::max((x - e0) / (e1 - e0), 0.0), 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/* Mirrors the device kernel exactly (FP64 arithmetic on sanitized inputs). */
static void ref_apply_pixel(const float* src, const float* dm_p, const float* bm_p, const float* pm_p,
                            float* dst, const FditDodgeBurnConfig& c) {
    const float pm_raw = pm_p ? pm_p[0] : 0.0f;
    const float dm_raw = dm_p ? dm_p[0] : 0.0f;
    const float bm_raw = bm_p ? bm_p[0] : 0.0f;
    /* Mirror the device mask sanitization: non-finite -> 0, finite clamped to [0,1]. */
    auto san_mask = [](float v) { return std::isfinite(v) ? std::min(std::max(v, 0.0f), 1.0f) : 0.0f; };
    const double dm = san_mask(dm_raw);
    const double bm = san_mask(bm_raw);
    const double pm = pm_p ? san_mask(pm_raw) : 0.0;

    /* Neutral-strength configs are an exact passthrough on the device too (guarded by dst != src). */
    if ((c.dodge_strength <= 0.0f && c.burn_strength <= 0.0f && c.burn_chroma_boost <= 0.0f && c.dodge_chroma_taper <= 0.0f) ||
        pm >= c.protect_thresh || c.opacity <= 0.0f || (dm <= 0.0 && bm <= 0.0)) {
        std::memcpy(dst, src, 3 * sizeof(float)); // exact passthrough (device copies raw bits too)
        return;
    }

    auto san_rgb = [](float v) { return std::isfinite(v) ? std::min(std::max(v, 0.0f), 1.0f) : 0.0f; };
    double r = san_rgb(src[0]), g = san_rgb(src[1]), b = san_rgb(src[2]);
    if (!c.input_is_linear) { r = ref_srgb_to_lin(r); g = ref_srgb_to_lin(g); b = ref_srgb_to_lin(b); }
    r = std::min(std::max(r, 0.0), 1.0); g = std::min(std::max(g, 0.0), 1.0); b = std::min(std::max(b, 0.0), 1.0);

    const double L0 = r, G0 = g, B0 = b;
    double L, a, bb; ref_rgb_to_oklab(r, g, b, L, a, bb);

    const double w_dodge = dm * (1.0 - ref_smoothstep(c.dodge_l_ceil - 0.15, c.dodge_l_ceil, L)) * ref_smoothstep(0.05, 0.25, L);
    const double w_burn = bm * ref_smoothstep(c.burn_l_floor, c.burn_l_floor + 0.15, L) * (1.0 - ref_smoothstep(0.75, 0.95, L));

    /* Mirror the device zero-weight bypass: both weights non-positive => untouched linear color. */
    double pr = L0, pg = G0, pb = B0;
    if (w_dodge > 0.0 || w_burn > 0.0) {
        const double dL = c.dodge_strength * w_dodge * (1.0 - L) - c.burn_strength * w_burn * L;
        const double L_new = std::min(std::max(L + dL, 0.0), 1.0);

        double cscale = std::min(std::max(1.0 + c.burn_chroma_boost * w_burn - c.dodge_chroma_taper * w_dodge, 0.2), 1.8);
        double a1 = a * cscale, b1 = bb * cscale;

        { /* fixed-L chroma bisection mirroring the device: bisect t in [0,1] at fixed L (22 iters) */
          double rr, gg, bl2; ref_oklab_to_rgb(L_new, a1, b1, rr, gg, bl2);
          if (!ref_in_gamut(rr, gg, bl2)) {
              double lo = 0.0, hi = 1.0;
              for (int i = 0; i < 22; ++i) {
                  double mid = 0.5 * (lo + hi); ref_oklab_to_rgb(L_new, a1 * mid, b1 * mid, rr, gg, bl2);
                  if (ref_in_gamut(rr, gg, bl2)) lo = mid; else hi = mid;
              }
              a1 *= lo; b1 *= lo;
          }
        }

        ref_oklab_to_rgb(L_new, a1, b1, pr, pg, pb);
    }

    /* opacity blend in linear light against the original sanitized linear color */
    pr = L0 + (pr - L0) * c.opacity;
    pg = G0 + (pg - G0) * c.opacity;
    pb = B0 + (pb - B0) * c.opacity;

    if (!c.input_is_linear) { pr = ref_lin_to_srgb(pr); pg = ref_lin_to_srgb(pg); pb = ref_lin_to_srgb(pb); }
    auto fin = [](double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; };
    dst[0] = static_cast<float>(fin(pr));
    dst[1] = static_cast<float>(fin(pg));
    dst[2] = static_cast<float>(fin(pb));
}

/* ---- deterministic LCG fill in [lo, hi] ---- */
static void fill_lcg(float* out, size_t n, float lo, float hi, uint32_t seed) {
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        out[i] = lo + (hi - lo) * (static_cast<double>(s >> 8) / 16777216.0);
    }
}

/* ---- tests ---- */

static void test_layout_and_defaults() {
    EXPECT(sizeof(FditDodgeBurnConfig) == 48, "config sizeof == 48");
    EXPECT(alignof(FditDodgeBurnConfig) == 4, "config alignof == 4");

    FditDodgeBurnConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_dodge_burn_default_config(&cfg);
    EXPECT(cfg.dodge_strength == 0.07f && cfg.burn_strength == 0.13f, "default strengths");
    EXPECT(cfg.dodge_l_ceil == 0.84f && cfg.burn_l_floor == 0.12f, "default bands");
    EXPECT(cfg.burn_chroma_boost == 0.12f && cfg.dodge_chroma_taper == 0.25f, "default chroma knobs");
    EXPECT(cfg.opacity == 1.0f && cfg.protect_thresh == 0.999f, "default opacity/protect");
    EXPECT(cfg.input_is_linear == 0 && cfg.reserved0 == 0 && cfg.reserved1 == 0 && cfg.reserved2 == 0, "default flags/reserved");

    fdit_dodge_burn_default_config(nullptr); // NULL-safe no-op must not crash
}

static void test_error_codes() {
    const int W = 32, H = 24;
    const size_t rgb_bytes = (size_t)W * H * 3 * sizeof(float);
    const size_t mask_bytes = (size_t)W * H * sizeof(float);

    DevBuf src(rgb_bytes), dst(rgb_bytes), dm(mask_bytes), bm(mask_bytes), pm(mask_bytes), odd(rgb_bytes + 8);
    FditDodgeBurnConfig cfg;
    fdit_dodge_burn_default_config(&cfg);

    /* -1: NULL required pointers */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(nullptr, nullptr, nullptr, nullptr, dst.p, W, H, &cfg, nullptr) == -1, "NULL src -> -1");
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, nullptr, W, H, &cfg, nullptr) == -1, "NULL dst -> -1");
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, nullptr, nullptr) == -1, "NULL cfg -> -1");

    /* -2: bad dims / overflow */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, 0, H, &cfg, nullptr) == -2, "width 0 -> -2");
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, -3, &cfg, nullptr) == -2, "negative height -> -2");
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, INT32_MAX, INT32_MAX, &cfg, nullptr) == -2, "overflow dims -> -2");

    /* -2: invalid / non-finite cfg */
    FditDodgeBurnConfig bad; fdit_dodge_burn_default_config(&bad); bad.dodge_strength = NAN;
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr) == -2, "NaN strength -> -2");
    fdit_dodge_burn_default_config(&bad); bad.burn_l_floor = 0.9f; // >= dodge_l_ceil (inverted band)
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr) == -2, "floor>=ceil -> -2");
    fdit_dodge_burn_default_config(&bad); bad.reserved1 = 7;
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr) == -2, "reserved!=0 -> -2");
    fdit_dodge_burn_default_config(&bad); bad.opacity = NAN;
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr) == -2, "NaN opacity -> -2");
    fdit_dodge_burn_default_config(&bad); bad.input_is_linear = 2;
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr) == -2, "bad linear flag -> -2");

    /* -2: misaligned (<4B) pointers */
    float* odd_src = reinterpret_cast<float*>(reinterpret_cast<char*>(odd.p) + 1);
    float* odd_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(dst.p) + 1);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(odd_src, nullptr, nullptr, nullptr, dst.p, W, H, &cfg, nullptr) == -2, "misaligned src -> -2");
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, odd_dst, W, H, &cfg, nullptr) == -2, "misaligned dst -> -2");


    /* -2: partial overlap rejected */
    float* partial = reinterpret_cast<float*>(reinterpret_cast<char*>(src.p) + 4);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, partial, W, H, &cfg, nullptr) == -2, "partial overlap -> -2");

    /* -2: dst aliasing any mask rejected */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, nullptr, nullptr, dm.p, W, H, &cfg, nullptr) == -2, "dst==dodge -> -2");
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, bm.p, nullptr, bm.p, W, H, &cfg, nullptr) == -2, "dst==burn -> -2");
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, pm.p, pm.p, W, H, &cfg, nullptr) == -2, "dst==protect -> -2");

    /* dst==src in-place PASS */
    upload(src.p, std::vector<float>((size_t)W * H * 3, 0.5f));
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, src.p, W, H, &cfg, nullptr) == 0, "in-place dst==src rc==0");

    CHECK_CUDA(cudaGetLastError());
}

static void download_bits(const DevBuf& b, std::vector<uint32_t>& out) {
    out.resize(b.bytes / sizeof(uint32_t));
    CHECK_CUDA(cudaMemcpy(out.data(), b.p, b.bytes, cudaMemcpyDeviceToHost));
}

static void test_zero_ulp_invariance() {
    const int W = 64, H = 48;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);
    const size_t mask_bytes = npix * sizeof(float);

    DevBuf src(rgb_bytes), dst(rgb_bytes), dm(mask_bytes), bm(mask_bytes), pm(mask_bytes);

    std::vector<float> host_src(rgb_bytes / sizeof(float));
    fill_lcg(host_src.data(), host_src.size(), 0.0f, 1.0f, 777u);
    host_src[3] = NAN; host_src[4] = 1e38f; host_src[5] = -1e38f; /* hostile pixel */
    upload(src.p, host_src);

    std::vector<float> ones(npix, 1.0f), zeros(npix, 0.0f);
    upload(dm.p, ones); upload(bm.p, ones); upload(pm.p, zeros);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);

    std::vector<uint32_t> src_bits(rgb_bytes / sizeof(uint32_t));
    std::memcpy(src_bits.data(), host_src.data(), rgb_bytes);

    /* Case A: opacity == 0 -> exact passthrough */
    FditDodgeBurnConfig cA = cfg; cA.opacity = 0.0f;
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &cA, nullptr) == 0, "opacity==0 rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    { std::vector<uint32_t> got; download_bits(dst, got);
      EXPECT(std::memcmp(got.data(), src_bits.data(), rgb_bytes) == 0, "opacity==0 exact 0-ULP"); }

    /* Case B: both masks zero (NULL masks behave as zero) -> exact passthrough */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, pm.p, dst.p, W, H, &cfg, nullptr) == 0, "zero masks rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    { std::vector<uint32_t> got; download_bits(dst, got);
      EXPECT(std::memcmp(got.data(), src_bits.data(), rgb_bytes) == 0, "both masks zero exact 0-ULP"); }

    /* Case D: explicit zero mask buffers containing NaN entries -> still exact passthrough */
    {
        std::vector<float> hostile(npix, 0.0f);
        for (size_t i = 2; i < npix; i += 5) hostile[i] = NAN;
        upload(dm.p, hostile); upload(bm.p, hostile);
        EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &cfg, nullptr) == 0, "zero+NaN masks rc");
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint32_t> got; download_bits(dst, got);
        EXPECT(std::memcmp(got.data(), src_bits.data(), rgb_bytes) == 0, "zero(+NaN) masks exact 0-ULP passthrough");
    }

    /* Case C: protect >= thresh everywhere -> exact passthrough incl. NaN pixel bits */
    upload(pm.p, ones);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &cfg, nullptr) == 0, "protect rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    { std::vector<uint32_t> got; download_bits(dst, got);
      EXPECT(std::memcmp(got.data(), src_bits.data(), rgb_bytes) == 0, "protect>=thresh exact 0-ULP (NaN bits preserved)"); }

    /* Sanity: unprotected full-strength run must actually change pixels.
       Case D left dm/bm zeroed (NaN-sanitized), so re-upload active masks first or every pixel would passthrough. */
    upload(dm.p, ones); upload(bm.p, ones); upload(pm.p, zeros);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &cfg, nullptr) == 0, "baseline rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    { std::vector<uint32_t> got; download_bits(dst, got);
      EXPECT(std::memcmp(got.data(), src_bits.data(), rgb_bytes) != 0, "baseline processed pixels"); }

    CHECK_CUDA(cudaGetLastError());
}

/* Perceptual L of an sRGB triple via the same OKLab transform (host FP64). */
static double perceptual_L(float r, float g, float b) {
    double lr = ref_srgb_to_lin(r), lg = ref_srgb_to_lin(g), lb = ref_srgb_to_lin(b);
    double L, a, bb; ref_rgb_to_oklab(lr, lg, lb, L, a, bb);
    return L;
}

static void test_monotonic_sculpt() {
    const int W = 8, H = 8;
    const size_t npix = (size_t)W * H;
    DevBuf src(npix * 3 * sizeof(float)), dst(npix * 3 * sizeof(float));
    DevBuf dm(npix * sizeof(float)), bm(npix * sizeof(float)), pm(npix * sizeof(float));

    std::vector<float> mid(npix * 3, 0.35f); /* L ~ 0.36: inside both bands */
    upload(src.p, mid);
    std::vector<float> ones(npix, 1.0f), zeros(npix, 0.0f);
    upload(pm.p, zeros);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);
    const double L_base = perceptual_L(0.35f, 0.35f, 0.35f);

    /* Dodge only: L strictly rises and stays below dodge_l_ceil */
    upload(dm.p, ones); upload(bm.p, zeros);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &cfg, nullptr) == 0, "dodge rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    { std::vector<float> out(npix * 3); CHECK_CUDA(cudaMemcpy(out.data(), dst.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double Ld = perceptual_L(out[0], out[1], out[2]);
      EXPECT(Ld > L_base && Ld < cfg.dodge_l_ceil, "dodge raises L strictly below ceiling"); }

    /* Burn only: L strictly falls and stays above burn_l_floor */
    upload(dm.p, zeros); upload(bm.p, ones);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &cfg, nullptr) == 0, "burn rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    { std::vector<float> out(npix * 3); CHECK_CUDA(cudaMemcpy(out.data(), dst.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double Lb = perceptual_L(out[0], out[1], out[2]);
      EXPECT(Lb < L_base && Lb > cfg.burn_l_floor, "burn lowers L strictly above floor"); }

    CHECK_CUDA(cudaGetLastError());
}

static void test_reference_parity() {
    const int W = 128, H = 96;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);
    const size_t mask_bytes = npix * sizeof(float);

    DevBuf src(rgb_bytes), dst(rgb_bytes), dm(mask_bytes), bm(mask_bytes), pm(mask_bytes);

    std::vector<float> h_src(rgb_bytes / sizeof(float));
    fill_lcg(h_src.data(), h_src.size(), -0.2f, 1.2f, 4242u); /* exercises clamping/sanitization */
    std::vector<float> h_dm(npix), h_bm(npix), h_pm(npix);
    fill_lcg(h_dm.data(), npix, -0.3f, 1.5f, 11u);
    fill_lcg(h_bm.data(), npix, -0.3f, 1.5f, 22u);
    fill_lcg(h_pm.data(), npix, 0.0f, 1.0f, 33u);
    for (size_t i = 0; i < npix; i += 97) h_pm[i] = 1.0f; /* force some protected pixels */
    upload(src.p, h_src); upload(dm.p, h_dm); upload(bm.p, h_bm); upload(pm.p, h_pm);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &cfg, nullptr) == 0, "parity rc");
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got(rgb_bytes / sizeof(float));
    CHECK_CUDA(cudaMemcpy(got.data(), dst.p, rgb_bytes, cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < npix; ++i) {
        float ref[3];
        ref_apply_pixel(&h_src[3 * i], &h_dm[i], &h_bm[i], &h_pm[i], ref, cfg);
        for (int k = 0; k < 3; ++k) {
            float err = std::fabs(got[3 * i + k] - ref[k]);
            if (err > max_err) max_err = err;
        }
    }
    EXPECT(max_err <= 3e-5f, "FP64 CPU reference parity <= 3e-5 (max err)");

    /* linear-input variant */
    FditDodgeBurnConfig clim = cfg; clim.input_is_linear = 1;
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &clim, nullptr) == 0, "parity linear rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got.data(), dst.p, rgb_bytes, cudaMemcpyDeviceToHost));
    float max_err_lin = 0.0f;
    for (size_t i = 0; i < npix; ++i) {
        float ref[3];
        ref_apply_pixel(&h_src[3 * i], &h_dm[i], &h_bm[i], &h_pm[i], ref, clim);
        for (int k = 0; k < 3; ++k) {
            float err = std::fabs(got[3 * i + k] - ref[k]);
            if (err > max_err_lin) max_err_lin = err;
        }
    }
    EXPECT(max_err_lin <= 3e-5f, "linear parity <= 3e-5 (max err)");

    CHECK_CUDA(cudaGetLastError());
}

static void test_sanitization() {
    const int W = 16, H = 16;
    const size_t npix = (size_t)W * H;
    DevBuf src(npix * 3 * sizeof(float)), dst(npix * 3 * sizeof(float));
    DevBuf dm(npix * sizeof(float)), bm(npix * sizeof(float)), pm(npix * sizeof(float));

    std::vector<float> h_src(npix * 3), h_dm(npix), h_bm(npix), h_pm(npix, 0.0f);
    fill_lcg(h_src.data(), h_src.size(), 0.0f, 1.0f, 5u);
    for (size_t i = 0; i < npix; ++i) { /* inject NaN / Inf / huge values */
        h_src[3 * i + 0] = NAN;
        h_src[3 * i + 1] = (i % 2) ? INFINITY : -INFINITY;
        h_src[3 * i + 2] = (i % 3) ? 1e38f : -1e38f;
        /* Hostile masks (NaN/Inf/-Inf), but keep >=1 active mask per pixel: when both would sanitize to
           zero (e.g. i%20==0) force dodge active so no pixel hits the 0-ULP raw-bits passthrough. */
        float dmv = (i % 5 == 0) ? NAN : ((i % 7 == 0) ? INFINITY : 1.0f);
        float bmv = (i % 4 == 0) ? -INFINITY : 1.0f;
        auto san_mask_local = [](float v) { return std::isfinite(v) ? std::min(std::max(v, 0.0f), 1.0f) : 0.0f; };
        if (san_mask_local(dmv) <= 0.0f && san_mask_local(bmv) <= 0.0f) dmv = 1.0f;
        h_dm[i] = dmv;
        h_bm[i] = bmv;
    }
    upload(src.p, h_src); upload(dm.p, h_dm); upload(bm.p, h_bm); upload(pm.p, h_pm);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, pm.p, dst.p, W, H, &cfg, nullptr) == 0, "sanitize rc");
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got(npix * 3);
    CHECK_CUDA(cudaMemcpy(got.data(), dst.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool all_finite_in_range = true;
    for (float v : got) if (!std::isfinite(v) || v < 0.0f || v > 1.0f) all_finite_in_range = false;
    EXPECT(all_finite_in_range, "all outputs finite and clamped [0,1]");

    /* NaN-bit scan on raw output bits */
    std::vector<uint32_t> bits;
    download_bits(dst, bits);
    bool no_nan_bits = true;
    for (uint32_t u : bits) if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u) no_nan_bits = false;
    EXPECT(no_nan_bits, "no NaN bits in processed output");

    CHECK_CUDA(cudaGetLastError());
}

static void poison_qnan(DevBuf& b) { /* fill device buffer with qNaN pattern via H2D memcpy (never host data() into a kernel) */
    std::vector<uint32_t> pat(b.bytes / sizeof(uint32_t), 0x7FC00001u);
    CHECK_CUDA(cudaMemcpy(b.p, pat.data(), b.bytes, cudaMemcpyHostToDevice));
}

static void test_cuda_graph() {
    const int W = 64, H = 48;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);

    DevBuf src(rgb_bytes), dst_direct(rgb_bytes), dst_replay(rgb_bytes), dm(npix * sizeof(float)), bm(npix * sizeof(float));

    std::vector<float> h_src(rgb_bytes / sizeof(float));
    fill_lcg(h_src.data(), h_src.size(), 0.0f, 1.0f, 99u);
    std::vector<float> ones(npix, 1.0f);
    upload(src.p, h_src); upload(dm.p, ones); upload(bm.p, ones);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);

    /* Warm up once before capture (CUDA test hygiene). */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst_direct.p, W, H, &cfg, nullptr) == 0, "warmup");
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    /* Poison replay target before capture so any missed write is caught. */
    poison_qnan(dst_replay);
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    const int32_t rc = fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst_replay.p, W, H, &cfg, stream);
    CHECK_CUDA(cudaGetLastError());
    cudaGraph_t graph;
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    EXPECT(rc == 0, "captured launch rc must be 0");

    cudaGraphExec_t exec;
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<uint32_t> bits_direct;
    download_bits(dst_direct, bits_direct);

    for (int rep = 0; rep < 2; ++rep) {
        poison_qnan(dst_replay); /* poison before each replay */
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<uint32_t> bits_replay;
        download_bits(dst_replay, bits_replay);
        EXPECT(bits_replay == bits_direct, "graph replay bit-exact parity");
    }

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
}

static void test_26mp_latency_and_vram() {
    const int W = 6240, H = 4160; /* 25.96 MP */
    const size_t rgb_bytes = (size_t)W * H * 3 * sizeof(float);

    DevBuf src(rgb_bytes), dst(rgb_bytes), dm((size_t)W * H * sizeof(float)), bm((size_t)W * H * sizeof(float));

    std::vector<float> h_src((size_t)W * H * 3);
    fill_lcg(h_src.data(), h_src.size(), 0.0f, 1.0f, 31337u);
    upload(src.p, h_src);
    std::vector<float> ones((size_t)W * H, 1.0f);
    upload(dm.p, ones); upload(bm.p, ones);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);

    /* Warm up once before timing / leak assertions (hygiene rule 4). */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst.p, W, H, &cfg, nullptr) == 0, "26MP warmup");
    CHECK_CUDA(cudaDeviceSynchronize());

    auto t0 = std::chrono::steady_clock::now();
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst.p, W, H, &cfg, nullptr) == 0, "26MP timed");
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    EXPECT(ms < 4.0, "26MP latency must be < 4 ms");

    /* 3-cycle zero-workspace VRAM leak check (delta == 0 after warm-up). */
    size_t free_prev = 0, total = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_prev, &total));
    for (int cycle = 0; cycle < 3; ++cycle) {
        EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst.p, W, H, &cfg, nullptr) == 0, "leak cycle");
        CHECK_CUDA(cudaDeviceSynchronize());
        size_t free_now = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_now, &total));
        EXPECT(free_now == free_prev, "VRAM delta must be 0 B per cycle");
        free_prev = free_now;
    }

    CHECK_CUDA(cudaGetLastError());
}

int main() {
    std::printf("== fdit-w21d dodge & burn suite ==\n");

    test_layout_and_defaults();
    test_error_codes();
    test_zero_ulp_invariance();
    test_monotonic_sculpt();
    test_reference_parity();
    test_sanitization();
    test_cuda_graph();
    test_26mp_latency_and_vram();

    if (g_failures == 0) { std::printf("ALL TESTS PASSED\n"); return 0; }
    std::printf("%d FAILURE(S)\n", g_failures);
    return 1;
}
