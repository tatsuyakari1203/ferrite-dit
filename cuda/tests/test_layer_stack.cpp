/*
 * Ferrite-DiT Wave FD-W19b — Pure-CUDA Masked Layer Compositor test suite (parity + invariants +
 * fail-closed + CUDA Graph + benchmark). Covers struct layout, default config, full -1/-2 error
 * matrix with in-place dst==base PASS, FP64 CPU reference parity across all 10 blend modes plus
 * Blend-If splits on 128x96 (max_abs_err <= 2e-5), exact 0-ULP invariance (opacity==0, mask==0,
 * Blend-If==0, protect>=thresh), white neutrality in LUMINOSITY/COLOR, NaN/Inf sanitization,
 * CUDA Graph capture/replay with real 0x7FC00001u qNaN poison, and a 26 MP latency benchmark
 * (< 4 ms) plus 3-cycle cudaMemGetInfo delta == 0 B VRAM leak check. All device memory goes through
 * cudaMalloc + cudaMemcpyHostToDevice with byte counts multiplied by sizeof(T); outputs poisoned
 * before Graph capture/replay; NaN checked via std::isnan and uint32_t bit inspection.
 */

#include "fdit_layer_stack.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CHECK_CUDA(call, msg) do { \
    const cudaError_t _e = (call); \
    if (_e == cudaSuccess) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (%s, line %d)\n", (msg), cudaGetErrorString(_e), __LINE__); } \
} while (0)

static bool f32_is_nan_bits(float x) {           /* NaN via uint32_t bit pattern */
    uint32_t u; std::memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

static bool bits_equal(float a, float b) {       /* exact bit-for-bit float equality */
    uint32_t ua, ub; std::memcpy(&ua, &a, sizeof(ua)); std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static bool scan_all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i]) || f32_is_nan_bits(v[i])) return false;
    }
    return true;
}

static uint32_t lcg32(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }

static void fill_random_rgb(std::vector<float>& v, size_t n_elems, uint32_t seed) {
    v.resize(n_elems);
    uint32_t s = seed;
    for (size_t i = 0; i < n_elems; ++i) {
        v[i] = (float)(lcg32(s) >> 8) * (1.0f / 16777216.0f);   /* [0,1) */
    }
}

static float* dev_alloc_bytes(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess || !p) return nullptr;
    return reinterpret_cast<float*>(p);
}

static void upload_f32(float* dst, const std::vector<float>& src) {
    cudaMemcpy(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);
}

static void download_f32(std::vector<float>& dst, const float* src, size_t n_elems) {
    dst.resize(n_elems);
    cudaMemcpy(dst.data(), src, n_elems * sizeof(float), cudaMemcpyDeviceToHost);
}

/* ================================================================== */
/* CPU FP64 reference mirroring the device pipeline exactly.           */
/* ================================================================== */

static double ref_fin01(double v) {
    if (!std::isfinite(v)) return 0.0;
    return std::min(1.0, std::max(0.0, v));
}

static double ref_smoothstep(double lo, double hi, double x) {
    double t = (x - lo) / (hi - lo);
    t = std::min(1.0, std::max(0.0, t));
    return t * t * (3.0 - 2.0 * t);
}

static double ref_wblk(double y, double lo, double hi) {
    return (hi > lo) ? ref_smoothstep(lo, hi, y) : (y >= lo ? 1.0 : 0.0);
}

static double ref_wwht(double y, double lo, double hi) {
    return (hi > lo) ? (1.0 - ref_smoothstep(lo, hi, y)) : (y <= hi ? 1.0 : 0.0);
}

static double ref_srgb_to_lin(double v) {
    return (v <= 0.04045) ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
}

static double ref_lin_to_srgb(double v) {
    v = std::min(1.0, std::max(0.0, v));
    return (v <= 0.0031308) ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
}

static void ref_oklab_fwd(double r, double g, double b, double& L, double& A, double& Bc) {
    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double lc = std::cbrt(l), mc = std::cbrt(m), sc = std::cbrt(s);
    L  = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
    A  = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
    Bc = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
}

static void ref_oklab_inv_clamp(double L, double A, double Bc, double& r, double& g, double& b) {
    const double lc = L + 0.3963377774 * A + 0.2158037573 * Bc;
    const double mc = L - 0.1055613458 * A - 0.0638541728 * Bc;
    const double sc = L - 0.0894841775 * A - 1.2914855480 * Bc;
    const double l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    r = std::min(1.0, std::max(0.0, r));
    g = std::min(1.0, std::max(0.0, g));
    b = std::min(1.0, std::max(0.0, b));
}

static void ref_blend_rgb(int mode, int input_is_linear,
                          double br, double bg, double bb,
                          double tr, double tg, double tb,
                          double& orr, double& ogg, double& obb) {
    switch (mode) {
    case FDIT_BLEND_NORMAL:       orr = tr; ogg = tg; obb = tb; break;
    case FDIT_BLEND_MULTIPLY:     orr = br * tr; ogg = bg * tg; obb = bb * tb; break;
    case FDIT_BLEND_SCREEN:       orr = br + tr - br * tr; ogg = bg + tg - bg * tg; obb = bb + tb - bb * tb; break;
    case FDIT_BLEND_OVERLAY:
        orr = (br < 0.5) ? 2.0 * br * tr : 1.0 - 2.0 * (1.0 - br) * (1.0 - tr);
        ogg = (bg < 0.5) ? 2.0 * bg * tg : 1.0 - 2.0 * (1.0 - bg) * (1.0 - tg);
        obb = (bb < 0.5) ? 2.0 * bb * tb : 1.0 - 2.0 * (1.0 - bb) * (1.0 - tb);
        break;
    case FDIT_BLEND_SOFT_LIGHT: {
        const double kr = 2.0 * tr - 1.0, kg = 2.0 * tg - 1.0, kb = 2.0 * tb - 1.0;
        orr = (tr <= 0.5) ? br + kr * br * (1.0 - br) : br + kr * (std::sqrt(br) - br);
        ogg = (tg <= 0.5) ? bg + kg * bg * (1.0 - bg) : bg + kg * (std::sqrt(bg) - bg);
        obb = (tb <= 0.5) ? bb + kb * bb * (1.0 - bb) : bb + kb * (std::sqrt(bb) - bb);
        break;
    }
    case FDIT_BLEND_HARD_LIGHT:
        orr = (tr < 0.5) ? 2.0 * br * tr : 1.0 - 2.0 * (1.0 - br) * (1.0 - tr);
        ogg = (tg < 0.5) ? 2.0 * bg * tg : 1.0 - 2.0 * (1.0 - bg) * (1.0 - tg);
        obb = (tb < 0.5) ? 2.0 * bb * tb : 1.0 - 2.0 * (1.0 - bb) * (1.0 - tb);
        break;
    case FDIT_BLEND_LINEAR_LIGHT:
        orr = std::min(1.0, std::max(0.0, br + 2.0 * tr - 1.0));
        ogg = std::min(1.0, std::max(0.0, bg + 2.0 * tg - 1.0));
        obb = std::min(1.0, std::max(0.0, bb + 2.0 * tb - 1.0));
        break;
    case FDIT_BLEND_COLOR_DODGE:
        orr = (tr >= 1.0) ? ((br > 0.0) ? 1.0 : 0.0) : std::min(1.0, std::max(0.0, br / (1.0 - tr)));
        ogg = (tg >= 1.0) ? ((bg > 0.0) ? 1.0 : 0.0) : std::min(1.0, std::max(0.0, bg / (1.0 - tg)));
        obb = (tb >= 1.0) ? ((bb > 0.0) ? 1.0 : 0.0) : std::min(1.0, std::max(0.0, bb / (1.0 - tb)));
        break;
    case FDIT_BLEND_LUMINOSITY: {
        if (!input_is_linear) {
            br = ref_srgb_to_lin(br); bg = ref_srgb_to_lin(bg); bb = ref_srgb_to_lin(bb);
            tr = ref_srgb_to_lin(tr); tg = ref_srgb_to_lin(tg); tb = ref_srgb_to_lin(tb);
        }
        double Lt, At, Bt, Lb, Ab, Bb;
        ref_oklab_fwd(tr, tg, tb, Lt, At, Bt);
        ref_oklab_fwd(br, bg, bb, Lb, Ab, Bb);
        ref_oklab_inv_clamp(Lt, Ab, Bb, orr, ogg, obb);
        if (!input_is_linear) { orr = ref_lin_to_srgb(orr); ogg = ref_lin_to_srgb(ogg); obb = ref_lin_to_srgb(obb); }
        break;
    }
    case FDIT_BLEND_COLOR: {
        if (!input_is_linear) {
            br = ref_srgb_to_lin(br); bg = ref_srgb_to_lin(bg); bb = ref_srgb_to_lin(bb);
            tr = ref_srgb_to_lin(tr); tg = ref_srgb_to_lin(tg); tb = ref_srgb_to_lin(tb);
        }
        double Lt, At, Bt, Lb, Ab, Bb;
        ref_oklab_fwd(tr, tg, tb, Lt, At, Bt);
        ref_oklab_fwd(br, bg, bb, Lb, Ab, Bb);
        ref_oklab_inv_clamp(Lb, At, Bt, orr, ogg, obb);
        if (!input_is_linear) { orr = ref_lin_to_srgb(orr); ogg = ref_lin_to_srgb(ogg); obb = ref_lin_to_srgb(obb); }
        break;
    }
    default: orr = tr; ogg = tg; obb = tb; break;
    }
}

static void ref_composite(const std::vector<float>& base, const std::vector<float>& top,
                          const std::vector<float>* mask_opt, const std::vector<float>* protect_opt,
                          int width, int height, const FditLayerCompositeConfig& cfg,
                          std::vector<double>& out) {
    const size_t n = (size_t)width * height;
    out.assign(n * 3, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const size_t o = i * 3;
        if (protect_opt != nullptr) {
            const double p = ref_fin01((double)(*protect_opt)[i]);
            if (p >= (double)cfg.protect_thresh) {   /* exact sanitized base bits */
                out[o]     = ref_fin01((double)base[o]);
                out[o + 1] = ref_fin01((double)base[o + 1]);
                out[o + 2] = ref_fin01((double)base[o + 2]);
                continue;
            }
        }
        double m = mask_opt ? ref_fin01((double)(*mask_opt)[i]) : 1.0;
        if (cfg.invert_mask) m = 1.0 - m;
        if ((double)cfg.mask_feather_gamma != 1.0) m = std::pow(m, (double)cfg.mask_feather_gamma);

        const double br = ref_fin01((double)base[o]),     bg = ref_fin01((double)base[o + 1]), bb = ref_fin01((double)base[o + 2]);
        const double tr = ref_fin01((double)top[o]),      tg = ref_fin01((double)top[o + 1]),  tb = ref_fin01((double)top[o + 2]);
        const double y_top  = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb;
        const double y_base = 0.2126 * br + 0.7152 * bg + 0.0722 * bb;
        const double w_top   = ref_wblk(y_top, cfg.this_blk_lo, cfg.this_blk_hi) *
                               ref_wwht(y_top, cfg.this_wht_lo, cfg.this_wht_hi);
        const double w_under = ref_wblk(y_base, cfg.under_blk_lo, cfg.under_blk_hi) *
                               ref_wwht(y_base, cfg.under_wht_lo, cfg.under_wht_hi);
        double w = (double)cfg.opacity * m * w_top * w_under;
        if (!(w > 0.0)) {                            /* exact sanitized base bits */
            out[o] = br; out[o + 1] = bg; out[o + 2] = bb;
            continue;
        }
        w = std::min(w, 1.0);
        double rr, rg_, rb_;
        ref_blend_rgb(cfg.blend_mode, cfg.input_is_linear, br, bg, bb, tr, tg, tb, rr, rg_, rb_);
        out[o]     = std::min(1.0, std::max(0.0, br * (1.0 - w) + rr * w));
        out[o + 1] = std::min(1.0, std::max(0.0, bg * (1.0 - w) + rg_ * w));
        out[o + 2] = std::min(1.0, std::max(0.0, bb * (1.0 - w) + rb_ * w));
    }
}

/* ================================================================== */
/* Test sections.                                                       */
/* ================================================================== */

static void test_struct_and_defaults() {
    CHECK(sizeof(FditLayerCompositeConfig) == 64u, "sizeof(FditLayerCompositeConfig) == 64");
    CHECK(alignof(FditLayerCompositeConfig) == 4u, "alignof(FditLayerCompositeConfig) == 4");

    FditLayerCompositeConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));             /* poison then fill defaults */
    fdit_layer_composite_default_config(&cfg);
    CHECK(cfg.blend_mode == FDIT_BLEND_NORMAL, "default blend_mode == NORMAL");
    CHECK(cfg.opacity == 1.0f, "default opacity == 1.0f");
    CHECK(cfg.invert_mask == 0, "default invert_mask == 0");
    CHECK(cfg.mask_feather_gamma == 1.0f, "default mask_feather_gamma == 1.0f");
    CHECK(cfg.under_blk_lo == 0.0f && cfg.under_blk_hi == 0.0f, "default under black split 0/0");
    CHECK(cfg.under_wht_lo == 1.0f && cfg.under_wht_hi == 1.0f, "default under white split 1/1");
    CHECK(cfg.this_blk_lo == 0.0f && cfg.this_blk_hi == 0.0f, "default this black split 0/0");
    CHECK(cfg.this_wht_lo == 1.0f && cfg.this_wht_hi == 1.0f, "default this white split 1/1");
    CHECK(cfg.protect_thresh == 0.999f, "default protect_thresh == 0.999f");
    CHECK(cfg.input_is_linear == 0, "default input_is_linear == 0");
    CHECK(cfg.reserved0 == 0 && cfg.reserved1 == 0, "default reserved fields == 0");

    fdit_layer_composite_default_config(nullptr);     /* NULL-safe no-op: must not crash */
    ++g_pass;
}

static void test_error_matrix() {
    const int W = 32, H = 24;
    const size_t n = (size_t)W * H;
    const size_t ne = n * 3;
    std::vector<float> base(ne), top(ne), mask(n), protect(n);
    fill_random_rgb(base, ne, 11u);
    fill_random_rgb(top, ne, 22u);
    fill_random_rgb(mask, n, 33u);
    fill_random_rgb(protect, n, 44u);

    float* d_base = dev_alloc_bytes(ne * sizeof(float));
    float* d_top = dev_alloc_bytes(ne * sizeof(float));
    float* d_dst = dev_alloc_bytes(ne * sizeof(float));
    float* d_mask = dev_alloc_bytes(n * sizeof(float));
    float* d_prot = dev_alloc_bytes(n * sizeof(float));
    if (!d_base || !d_top || !d_dst || !d_mask || !d_prot) {
        CHECK(false, "dev alloc for error matrix");
        return;
    }
    upload_f32(d_base, base);
    upload_f32(d_top, top);
    upload_f32(d_mask, mask);
    upload_f32(d_prot, protect);

    FditLayerCompositeConfig cfg;
    fdit_layer_composite_default_config(&cfg);

    /* -1: NULL required pointers (base / top / dst / cfg). */
    CHECK(fdit_layer_composite_rgb_f32(nullptr, d_top, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == -1, "-1 NULL base");
    CHECK(fdit_layer_composite_rgb_f32(d_base, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == -1, "-1 NULL top");
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, nullptr, W, H, &cfg, nullptr) == -1, "-1 NULL dst");
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, nullptr, nullptr) == -1, "-1 NULL cfg");

    /* -2: bad dims / overflow. */
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, 0, H, &cfg, nullptr) == -2, "-2 width==0");
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, -3, &cfg, nullptr) == -2, "-2 height<0");
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, INT32_MAX, INT32_MAX, &cfg, nullptr) == -2, "-2 overflow dims");

    /* -2: invalid / non-finite cfg. */
    { FditLayerCompositeConfig c = cfg; c.blend_mode = -1;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 mode<0"); }
    { FditLayerCompositeConfig c = cfg; c.blend_mode = FDIT_BLEND_COLOR + 1;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 mode>9"); }
    { FditLayerCompositeConfig c = cfg; c.opacity = NAN;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 opacity NaN"); }
    { FditLayerCompositeConfig c = cfg; c.opacity = -0.01f;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 opacity<0"); }
    { FditLayerCompositeConfig c = cfg; c.opacity = 1.5f;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 opacity>1"); }
    { FditLayerCompositeConfig c = cfg; c.invert_mask = 2;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 invert_mask!=0/1"); }
    { FditLayerCompositeConfig c = cfg; c.mask_feather_gamma = 0.1f;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 gamma<0.25"); }
    { FditLayerCompositeConfig c = cfg; c.mask_feather_gamma = INFINITY;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 gamma Inf"); }
    { FditLayerCompositeConfig c = cfg; c.under_blk_lo = 0.7f; c.under_blk_hi = 0.3f;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 reversed under black split"); }
    { FditLayerCompositeConfig c = cfg; c.this_wht_lo = 0.8f; c.this_wht_hi = 0.2f;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 reversed this white split"); }
    { FditLayerCompositeConfig c = cfg; c.under_wht_lo = NAN;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 NaN split bound"); }
    { FditLayerCompositeConfig c = cfg; c.protect_thresh = 0.4f;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 protect_thresh<0.5"); }
    { FditLayerCompositeConfig c = cfg; c.protect_thresh = NAN;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 NaN protect_thresh"); }
    { FditLayerCompositeConfig c = cfg; c.input_is_linear = 3;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 input_is_linear!=0/1"); }
    { FditLayerCompositeConfig c = cfg; c.reserved0 = 1;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 reserved0!=0"); }
    { FditLayerCompositeConfig c = cfg; c.reserved1 = -7;
      CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == -2, "-2 reserved1!=0"); }

    /* -2: misalignment (<4B); validation never dereferences pointers. */
    {
        const float* mis = reinterpret_cast<const float*>(reinterpret_cast<const char*>(d_base) + 1);
        CHECK(fdit_layer_composite_rgb_f32(mis, d_top, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == -2,
              "-2 misaligned base");
    }

    /* -2: partial overlap (dst inside the base allocation range but not equal to it). */
    {
        float* d_alias = dev_alloc_bytes((ne + n) * sizeof(float));
        if (d_alias) {
            float* d_base_p = d_alias;
            float* d_dst_p = d_alias + ne - n;   /* overlaps base by n floats */
            CHECK(fdit_layer_composite_rgb_f32(d_base_p, d_top, nullptr, nullptr, d_dst_p, W, H, &cfg, nullptr) == -2,
                  "-2 partial overlap dst-in-base");
            cudaFree(d_alias);
        } else {
            CHECK(false, "dev alloc for partial overlap");
        }
    }

    /* -2: dst may not alias top/mask/protect even exactly; ONLY dst == base in-place is allowed. */
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_top, W, H, &cfg, nullptr) == -2,
          "-2 dst==top rejected");
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, d_mask, nullptr, d_mask, W, H, &cfg, nullptr) == -2,
          "-2 dst==mask rejected");
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, d_prot, d_prot, W, H, &cfg, nullptr) == -2,
          "-2 dst==protect rejected");

    /* Valid boundary configs must succeed (return 0). */
    {
        FditLayerCompositeConfig c = cfg;
        c.mask_feather_gamma = 0.25f; c.invert_mask = 1; c.input_is_linear = 1; c.protect_thresh = 0.5f;
        c.this_blk_lo = c.this_blk_hi = 0.4f; c.under_wht_lo = c.under_wht_hi = 0.6f;
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, d_mask, d_prot, d_dst, W, H, &c, nullptr) == 0,
              "boundary cfg succeeds");
    }

    /* Exact in-place dst == base IS allowed and produces correct output. */
    {
        FditLayerCompositeConfig c = cfg;
        c.blend_mode = FDIT_BLEND_MULTIPLY; c.opacity = 0.5f;
        std::vector<double> ref_out;
        ref_composite(base, top, nullptr, nullptr, W, H, c, ref_out);
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_base, W, H, &c, nullptr) == 0,
              "in-place dst==base returns 0");
        std::vector<float> got;
        download_f32(got, d_base, ne);
        double max_err = 0.0;
        bool finite = true;
        for (size_t i = 0; i < ne; ++i) {
            if (!std::isfinite(got[i])) finite = false;
            max_err = std::max(max_err, fabs((double)got[i] - ref_out[i]));
        }
        CHECK(finite && max_err <= 2e-5, "in-place result matches FP64 reference");
    }

    cudaFree(d_base); cudaFree(d_top); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

static void test_parity_all_modes() {
    const int W = 128, H = 96;
    const size_t n = (size_t)W * H;
    const size_t ne = n * 3;
    std::vector<float> base(ne), top(ne), mask(n), protect(n);
    fill_random_rgb(base, ne, 101u);
    fill_random_rgb(top, ne, 202u);
    fill_random_rgb(mask, n, 303u);
    /* protect map straddling the default threshold so some pixels take the fast path */
    protect.resize(n);
    for (size_t i = 0; i < n; ++i) protect[i] = ((i % 7u) == 0u) ? 1.0f : ((i % 3u) == 0u ? 0.5f : 0.25f);

    float* d_base = dev_alloc_bytes(ne * sizeof(float));
    float* d_top = dev_alloc_bytes(ne * sizeof(float));
    float* d_dst = dev_alloc_bytes(ne * sizeof(float));
    float* d_mask = dev_alloc_bytes(n * sizeof(float));
    float* d_prot = dev_alloc_bytes(n * sizeof(float));
    if (!d_base || !d_top || !d_dst || !d_mask || !d_prot) { CHECK(false, "dev alloc for parity"); return; }
    upload_f32(d_base, base); upload_f32(d_top, top); upload_f32(d_mask, mask); upload_f32(d_prot, protect);

    FditLayerCompositeConfig cfg_default;
    fdit_layer_composite_default_config(&cfg_default);

    struct Variant { FditLayerCompositeConfig cfg; bool use_mask; bool use_protect; const char* name; };
    std::vector<Variant> variants;
    {
        Variant v; v.cfg = cfg_default; v.use_mask = false; v.use_protect = false; v.name = "default";
        variants.push_back(v);
        v.cfg = cfg_default; v.cfg.opacity = 0.6f; v.name = "opacity";
        variants.push_back(v);
        v.cfg = cfg_default; v.cfg.invert_mask = 1; v.cfg.mask_feather_gamma = 2.5f; v.use_mask = true; v.name = "invert+gamma";
        variants.push_back(v);
        v.cfg = cfg_default; v.cfg.mask_feather_gamma = 4.0f; v.use_mask = true; v.name = "gamma-max";
        variants.push_back(v);
        v.cfg = cfg_default;
        v.cfg.this_blk_lo = 0.2f; v.cfg.this_blk_hi = 0.6f;
        v.cfg.this_wht_lo = 0.5f; v.cfg.this_wht_hi = 0.9f;
        v.cfg.under_blk_lo = 0.1f; v.cfg.under_blk_hi = 0.4f;
        v.cfg.under_wht_lo = 0.6f; v.cfg.under_wht_hi = 0.95f;
        v.name = "blend-if";
        variants.push_back(v);
        v.cfg = cfg_default; v.cfg.blend_mode = FDIT_BLEND_SOFT_LIGHT; v.cfg.opacity = 0.75f;
        v.cfg.this_blk_lo = 0.3f; v.cfg.this_blk_hi = 0.7f; v.use_mask = true; v.use_protect = true; v.name = "softlight+bi+protect";
        variants.push_back(v);
    }

    for (int mode = 0; mode <= FDIT_BLEND_COLOR; ++mode) {
        for (size_t vi = 0; vi < variants.size(); ++vi) {
            FditLayerCompositeConfig c = variants[vi].cfg;
            c.blend_mode = mode;
            const float* dm = variants[vi].use_mask ? d_mask : nullptr;
            const float* dp = variants[vi].use_protect ? d_prot : nullptr;
            CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, dm, dp, d_dst, W, H, &c, nullptr) == 0,
                  "parity launch success");
            std::vector<double> ref_out;
            ref_composite(base, top,
                          variants[vi].use_mask ? &mask : nullptr,
                          variants[vi].use_protect ? &protect : nullptr,
                          W, H, c, ref_out);
            std::vector<float> got;
            download_f32(got, d_dst, ne);
            double max_err = 0.0;
            bool finite = scan_all_finite(got.data(), ne);
            size_t prot_hits = 0;
            for (size_t i = 0; i < ne; ++i) {
                max_err = std::max(max_err, fabs((double)got[i] - ref_out[i]));
            }
            if (variants[vi].use_protect) {
                for (size_t i = 0; i < n; ++i) {
                    if (protect[i] >= c.protect_thresh) {
                        ++prot_hits;
                        bool exact = bits_equal(got[i * 3], base[i * 3]) &&
                                     bits_equal(got[i * 3 + 1], base[i * 3 + 1]) &&
                                     bits_equal(got[i * 3 + 2], base[i * 3 + 2]);
                        if (!exact) { max_err = 1.0; break; }
                    }
                }
            }
            char msg[160];
            std::snprintf(msg, sizeof(msg), "parity mode=%d variant=%s err=%.3e", mode, variants[vi].name, max_err);
            CHECK(finite && max_err <= 2e-5, msg);
            if (variants[vi].use_protect) CHECK(prot_hits > 0, "protect fast path exercised");
        }
    }

    cudaFree(d_base); cudaFree(d_top); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

static void test_zero_ulp_invariance() {
    const int W = 96, H = 64;
    const size_t n = (size_t)W * H;
    const size_t ne = n * 3;
    std::vector<float> base(ne), top(ne), mask(n), protect(n);
    fill_random_rgb(base, ne, 404u);
    fill_random_rgb(top, ne, 505u);

    float* d_base = dev_alloc_bytes(ne * sizeof(float));
    float* d_top = dev_alloc_bytes(ne * sizeof(float));
    float* d_dst = dev_alloc_bytes(ne * sizeof(float));
    float* d_mask = dev_alloc_bytes(n * sizeof(float));
    float* d_prot = dev_alloc_bytes(n * sizeof(float));
    if (!d_base || !d_top || !d_dst || !d_mask || !d_prot) { CHECK(false, "dev alloc for invariance"); return; }
    upload_f32(d_base, base); upload_f32(d_top, top);

    FditLayerCompositeConfig cfg;
    fdit_layer_composite_default_config(&cfg);

    /* opacity == 0 -> exact base bits for every mode */
    for (int mode = 0; mode <= FDIT_BLEND_COLOR; ++mode) {
        cfg.blend_mode = mode; cfg.opacity = 0.0f;
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == 0,
              "invariance launch (opacity)");
        std::vector<float> got;
        download_f32(got, d_dst, ne);
        bool exact = true;
        for (size_t i = 0; i < ne; ++i) if (!bits_equal(got[i], base[i])) { exact = false; break; }
        char msg[96]; std::snprintf(msg, sizeof(msg), "0-ULP opacity==0 mode=%d", mode);
        CHECK(exact, msg);
    }

    /* mask == 0 everywhere -> exact base bits */
    {
        cfg.blend_mode = FDIT_BLEND_OVERLAY; cfg.opacity = 1.0f;
        std::vector<float> zeros(n, 0.0f);
        upload_f32(d_mask, zeros);
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, d_mask, nullptr, d_dst, W, H, &cfg, nullptr) == 0,
              "invariance launch (mask)");
        std::vector<float> got;
        download_f32(got, d_dst, ne);
        bool exact = true;
        for (size_t i = 0; i < ne; ++i) if (!bits_equal(got[i], base[i])) { exact = false; break; }
        CHECK(exact, "0-ULP mask==0");
    }

    /* Blend-If == 0 (top white-split gate excludes every pixel: Y <= 0 never holds) */
    {
        cfg.blend_mode = FDIT_BLEND_SCREEN;
        cfg.this_wht_lo = 0.0f; cfg.this_wht_hi = 0.0f;   /* w_wht = (Y <= 0 ? 1 : 0) == 0 */
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == 0,
              "invariance launch (blend-if)");
        std::vector<float> got;
        download_f32(got, d_dst, ne);
        bool exact = true;
        for (size_t i = 0; i < ne; ++i) if (!bits_equal(got[i], base[i])) { exact = false; break; }
        CHECK(exact, "0-ULP Blend-If==0");
        cfg.this_wht_lo = 1.0f; cfg.this_wht_hi = 1.0f;
    }

    /* protect >= thresh -> exact base bits even with full blend weight */
    {
        cfg.blend_mode = FDIT_BLEND_MULTIPLY; cfg.protect_thresh = 0.9f;
        std::vector<float> pmap(n);
        for (size_t i = 0; i < n; ++i) pmap[i] = ((i % 2u) == 0u) ? 1.0f : 0.1f;
        upload_f32(d_prot, pmap);
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, d_prot, d_dst, W, H, &cfg, nullptr) == 0,
              "invariance launch (protect)");
        std::vector<float> got;
        download_f32(got, d_dst, ne);
        bool exact_protected = true;
        size_t hits = 0;
        for (size_t i = 0; i < n; ++i) {
            if (pmap[i] >= cfg.protect_thresh) {
                ++hits;
                if (!bits_equal(got[i * 3], base[i * 3]) || !bits_equal(got[i * 3 + 1], base[i * 3 + 1]) ||
                    !bits_equal(got[i * 3 + 2], base[i * 3 + 2])) { exact_protected = false; break; }
            }
        }
        CHECK(hits > 0 && exact_protected, "0-ULP protect>=thresh");
    }

    cudaFree(d_base); cudaFree(d_top); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

/* ================================================================== */
/* White neutrality (OKLab COLOR + pure-white top) + NaN/Inf sanitize.  */
/* ================================================================== */

static void test_white_neutrality_and_nan() {
    const int W = 64, H = 48;
    const size_t n = (size_t)W * H;
    const size_t ne = n * 3;
    std::vector<float> base(ne), top(ne), mask(n), protect(n);
    fill_random_rgb(base, ne, 606u);
    top.assign(ne, 1.0f);                    /* pure white top layer */
    for (size_t i = 0; i < n; ++i) {         /* mixed non-finite inputs for sanitization coverage */
        const unsigned k = (unsigned)(i % 5u);
        mask[i]    = (k == 0u) ? NAN : ((k == 1u) ? INFINITY : ((k == 2u) ? -INFINITY : (float)(i % 7u) * 0.1f));
        protect[i] = (k == 3u) ? INFINITY : ((k == 4u) ? NAN : 0.2f);
    }

    float* d_base = dev_alloc_bytes(ne * sizeof(float));
    float* d_top = dev_alloc_bytes(ne * sizeof(float));
    float* d_dst = dev_alloc_bytes(ne * sizeof(float));
    float* d_mask = dev_alloc_bytes(n * sizeof(float));
    float* d_prot = dev_alloc_bytes(n * sizeof(float));
    if (!d_base || !d_top || !d_dst || !d_mask || !d_prot) { CHECK(false, "dev alloc for white/NaN"); return; }
    upload_f32(d_base, base); upload_f32(d_top, top); upload_f32(d_mask, mask); upload_f32(d_prot, protect);

    FditLayerCompositeConfig cfg;
    fdit_layer_composite_default_config(&cfg);

    /* COLOR mode with pure-white top -> neutral gray (OKLab a=b=0 is achromatic by construction). */
    {
        FditLayerCompositeConfig c = cfg; c.blend_mode = FDIT_BLEND_COLOR;
        std::vector<double> ref_out;
        ref_composite(base, top, nullptr, nullptr, W, H, c, ref_out);
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &c, nullptr) == 0,
              "white-neutral launch");
        std::vector<float> got;
        download_f32(got, d_dst, ne);
        bool finite = scan_all_finite(got.data(), ne);
        double max_err = 0.0;
        bool neutral = true;
        for (size_t i = 0; i < n; ++i) {
            for (int ch = 0; ch < 3; ++ch)
                max_err = std::max(max_err, fabs((double)got[i * 3 + ch] - ref_out[i * 3 + ch]));
            if (!(fabs((double)got[i * 3] - (double)got[i * 3 + 1]) <= 1e-4 &&
                  fabs((double)got[i * 3 + 1] - (double)got[i * 3 + 2]) <= 1e-4)) neutral = false;
        }
        CHECK(finite && neutral && max_err <= 2e-5,
              "COLOR + white top is neutral gray and matches FP64 reference");
    }

    /* NaN/Inf sanitization across every mode: outputs finite, zero NaN bits, FP64 parity. */
    for (int mode = 0; mode <= FDIT_BLEND_COLOR; ++mode) {
        FditLayerCompositeConfig c = cfg; c.blend_mode = mode; c.opacity = 0.8f;
        std::vector<double> ref_out;
        ref_composite(base, top, &mask, &protect, W, H, c, ref_out);
        char lmsg[96];
        std::snprintf(lmsg, sizeof(lmsg), "NaN sanitize launch mode=%d", mode);
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, d_mask, d_prot, d_dst, W, H, &c, nullptr) == 0, lmsg);
        std::vector<float> got;
        download_f32(got, d_dst, ne);
        bool finite = scan_all_finite(got.data(), ne);
        bool any_nan = false;
        double max_err = 0.0;
        for (size_t i = 0; i < ne; ++i) {
            if (std::isnan(got[i]) || f32_is_nan_bits(got[i])) any_nan = true;   /* std::isnan + uint32 bits */
            max_err = std::max(max_err, fabs((double)got[i] - ref_out[i]));
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "NaN sanitize finite no-NaN-bits mode=%d err=%.3e", mode, max_err);
        CHECK(finite && !any_nan && max_err <= 2e-5, msg);
    }

    cudaFree(d_base); cudaFree(d_top); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

/* ================================================================== */
/* CUDA Graph capture/replay with real qNaN poison before every replay. */
/* ================================================================== */

static void test_cuda_graph_capture_replay() {
    const int W = 64, H = 48;
    const size_t n = (size_t)W * H;
    const size_t ne = n * 3;
    std::vector<float> base(ne), top(ne);
    fill_random_rgb(base, ne, 707u);
    fill_random_rgb(top, ne, 808u);

    float* d_base = dev_alloc_bytes(ne * sizeof(float));
    float* d_top = dev_alloc_bytes(ne * sizeof(float));
    float* d_dst = dev_alloc_bytes(ne * sizeof(float));
    if (!d_base || !d_top || !d_dst) { CHECK(false, "dev alloc for graph"); return; }
    upload_f32(d_base, base); upload_f32(d_top, top);

    /* Real qNaN poison pattern 0x7FC00001u; byte counts always multiplied by sizeof(T). */
    std::vector<float> poison(ne);
    const uint32_t qnan_bits = 0x7FC00001u;
    for (size_t i = 0; i < ne; ++i) std::memcpy(&poison[i], &qnan_bits, sizeof(qnan_bits));

    FditLayerCompositeConfig cfg;
    fdit_layer_composite_default_config(&cfg);

    cudaStream_t s = nullptr;
    CHECK_CUDA(cudaStreamCreate(&s), "stream create");

    /* Warm up once before capture/assertions (house hygiene rule). */
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &cfg, s) == 0,
          "graph warmup launch");
    CHECK_CUDA(cudaStreamSynchronize(s), "warmup sync");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &cfg, s) == 0,
          "capture launch");
    CHECK_CUDA(cudaStreamEndCapture(s, &graph), "end capture");
    CHECK(graph != nullptr, "graph object created");
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0), "graph instantiate");

    std::vector<double> ref_out;
    ref_composite(base, top, nullptr, nullptr, W, H, cfg, ref_out);

    for (int cycle = 0; cycle < 3; ++cycle) {
        /* Poison the output buffer before every replay so stale data cannot mask a miss. */
        cudaMemcpy(d_dst, poison.data(), ne * sizeof(float), cudaMemcpyHostToDevice);
        CHECK_CUDA(cudaGraphLaunch(exec, s), "graph replay launch");
        CHECK_CUDA(cudaStreamSynchronize(s), "graph replay sync");
        std::vector<float> got;
        download_f32(got, d_dst, ne);
        bool finite = scan_all_finite(got.data(), ne);   /* catches any surviving qNaN poison */
        double max_err = 0.0;
        for (size_t i = 0; i < ne; ++i)
            max_err = std::max(max_err, fabs((double)got[i] - ref_out[i]));
        char msg[96];
        std::snprintf(msg, sizeof(msg), "graph replay cycle=%d finite+parity err=%.3e", cycle, max_err);
        CHECK(finite && max_err <= 2e-5, msg);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(s);
    cudaFree(d_base); cudaFree(d_top); cudaFree(d_dst);
}

/* ================================================================== */
/* 26 MP latency benchmark (< 4 ms) + 3-cycle VRAM leak check (0 B).   */
/* ================================================================== */

static long long vram_used_bytes() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
    return (long long)total_b - (long long)free_b;
}

static void test_bench_26mp_and_vram_leak() {
    const int W = 5120, H = 5120;                    /* ~26.2 MP */
    const size_t n = (size_t)W * H;
    const size_t ne = n * 3;
    std::vector<float> base(ne), top(ne);
    fill_random_rgb(base, ne, 909u);
    fill_random_rgb(top, ne, 1010u);

    float* d_base = dev_alloc_bytes(ne * sizeof(float));
    float* d_top = dev_alloc_bytes(ne * sizeof(float));
    float* d_dst = dev_alloc_bytes(ne * sizeof(float));
    if (!d_base || !d_top || !d_dst) { CHECK(false, "dev alloc for 26MP bench (~3x300MB)"); return; }
    upload_f32(d_base, base); upload_f32(d_top, top);

    FditLayerCompositeConfig cfg;
    fdit_layer_composite_default_config(&cfg);

    /* Warm up once before timing/leak assertions (house hygiene rule). */
    CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == 0,
          "bench warmup launch");
    CHECK_CUDA(cudaDeviceSynchronize(), "bench warmup sync");

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&e0), "event create e0");
    CHECK_CUDA(cudaEventCreate(&e1), "event create e1");
    float best_ms = 1e30f;
    for (int rep = 0; rep < 3; ++rep) {
        CHECK_CUDA(cudaEventRecord(e0), "event record start");
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == 0,
              "bench timed launch");
        CHECK_CUDA(cudaEventRecord(e1), "event record stop");
        CHECK_CUDA(cudaEventSynchronize(e1), "event sync");
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1), "elapsed time");
        best_ms = std::min(best_ms, ms);
    }
    char bmsg[96];
    std::snprintf(bmsg, sizeof(bmsg), "26MP composite < 4ms (best %.3f ms)", best_ms);
    CHECK(best_ms < 4.0f, bmsg);

    /* VRAM leak check: baseline AFTER warmup; delta must be exactly 0 B over 3 cycles. */
    const long long used0 = vram_used_bytes();
    CHECK(used0 >= 0, "memgetinfo baseline readable");
    bool leak_free = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        CHECK(fdit_layer_composite_rgb_f32(d_base, d_top, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == 0,
              "leak cycle launch");
        CHECK_CUDA(cudaDeviceSynchronize(), "leak cycle sync");
        const long long used = vram_used_bytes();
        if (used < 0 || used != used0) leak_free = false;
    }
    CHECK(leak_free, "cudaMemGetInfo delta == 0 B across 3 repeated cycles");

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_base); cudaFree(d_top); cudaFree(d_dst);
}

int main() {
    test_struct_and_defaults();
    test_error_matrix();
    test_parity_all_modes();
    test_zero_ulp_invariance();
    test_white_neutrality_and_nan();
    test_cuda_graph_capture_replay();
    test_bench_26mp_and_vram_leak();
    std::printf("layer_stack: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

