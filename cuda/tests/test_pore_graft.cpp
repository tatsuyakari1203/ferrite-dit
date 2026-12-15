/*
 * Ferrite-DiT Wave FD-W15a — Pore Grafting + COFb OKLCH Mix test suite (parity + invariants +
 * fail-closed + CUDA Graph + benchmark).
 *
 *   a) CPU FP64/FP32 exact reference parity for fdit_pore_graft_rgb_f32 (max_err < 2e-3 on a
 *      textured image with simulated blemish + global exposure shift proving the Band-1 gate keeps
 *      clean pores while suppressing blemish paste-back, plus protect_mask locking pixels bitwise
 *      to orig; tiny-image reflect folding; gate=0 RGB path; linear mode; extreme-cfg coverage).
 *   b) COFb OKLCH <-> Oklab invariants (t=0/1 0-ULP bitwise exact incl. t-map and clamped
 *      out-of-range t, neutral grey -> color zero chroma bow / zero hue jump vs pure linear-Oklab
 *      lerp, blue -> yellow smoothness vs the exact continuous reference, monotonicity of w(C) in
 *      n and sigma via distance-to-polar/linear-reference ordering on an in-gamut pair).
 *   c) Fail-closed edge cases (-1 / -2 matrices, NaN/Inf inputs stay finite, insufficient
 *      workspace, partial overlap rejection, exact in-place aliasing allowed).
 *   d) CUDA Graph capture & replay bit-exactness with poisoned outputs + 0 B VRAM leak over
 *      3 warm cycles (cudaMemGetInfo delta == 0 after one warm-up cycle).
 *   e) 26 MP (6240 x 4160) benchmarks on RTX 5060 Ti (cofb_oklch_mix < 5 ms, pore_graft < 45 ms).
 *
 * All device memory goes through cudaMalloc + cudaMemcpyHostToDevice (never host vector .data()
 * passed straight to a kernel); byte counts are always multiplied by sizeof(T); device output
 * buffers are poisoned before CUDA Graph capture & replay; NaN checks use std::isnan plus uint32_t
 * bit inspection.
 */

#include "fdit_pore_graft.h"

#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = (a), _b = (b); \
    const double _e = fabs(_a - _b); \
    if (_e <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s max_err=%.3e tol=%.3e (line %d)\n", \
                                 (msg), _e, (double)(tol), __LINE__); } \
} while (0)

static bool f32_is_nan_bits(float x) {           /* NaN via uint32_t bit pattern */
    uint32_t u; std::memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

static bool scan_all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i]) || f32_is_nan_bits(v[i])) return false;
    }
    return true;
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
/* CPU FP64 reference implementations mirroring the device pipelines. */
/* ================================================================== */

static double ref_fin(double v) { return std::isfinite(v) ? v : 0.0; }

static double ref_clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

/* BORDER_REFLECT_101 folding identical to the device helper. */
static int64_t ref_refl(int64_t i, int n) {
    if (n <= 1) return 0;
    const int64_t p = (int64_t)2 * (n - 1);
    int64_t r = i % p;
    if (r < 0) r += p;
    if (r > (int64_t)(n - 1)) r = p - r;
    return r;
}

/* Deterministic structured texture + noise in [0,1]. */
static std::vector<float> lcg_texture(int W, int H, uint32_t seed = 0xC0FFEEu) {
    std::vector<float> v((size_t)W * H * 3);
    uint32_t s = seed;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t o = ((size_t)y * W + x) * 3;
            s = s * 1664525u + 1013904223u; const double n0 = ((s >> 8) & 0xFFFFFFu) / 16777215.0;
            s = s * 1664525u + 1013904223u; const double n1 = ((s >> 8) & 0xFFFFFFu) / 16777215.0;
            s = s * 1664525u + 1013904223u; const double n2 = ((s >> 8) & 0xFFFFFFu) / 16777215.0;
            v[o]     = (float)ref_clamp01(0.5 + 0.30 * std::sin(0.21 * x + 0.13 * y) + 0.25 * (n0 - 0.5));
            v[o + 1] = (float)ref_clamp01(0.5 + 0.28 * std::sin(0.11 * x - 0.17 * y + 1.7) + 0.25 * (n1 - 0.5));
            v[o + 2] = (float)ref_clamp01(0.5 + 0.32 * std::sin(-0.09 * x + 0.19 * y + 4.1) + 0.25 * (n2 - 0.5));
        }
    }
    return v;
}

/* Separable Gaussian blur with exact reflect-101 folding and truncated radius R = min(max(1,ceil(3s)),64). */
static void ref_gauss(const std::vector<double>& src, std::vector<double>& dst,
                      int W, int H, int ch, double sigma) {
    int R = (int)std::ceil(3.0 * sigma);
    if (R < 1) R = 1;
    if (R > 64) R = 64;
    std::vector<double> w(2 * R + 1), tmp(src.size());
    double sum = 0.0;
    for (int k = -R; k <= R; ++k) { const double d = (double)k; w[k + R] = std::exp(-(d * d) / (2.0 * sigma * sigma)); sum += w[k + R]; }
    for (auto& x : w) x /= sum;
    const int64_t n = (int64_t)W * H * ch;
    for (int64_t e = 0; e < n; ++e) {                     /* horizontal pass */
        const int64_t pix = e / ch; const int ci = (int)(e - pix * ch);
        const int y = (int)(pix / W); const int x = (int)(pix - (int64_t)y * W);
        const bool plain = (x >= R && x + R <= W - 1);
        const int64_t rowbase = ((int64_t)y * W) * ch + ci;
        double acc = 0.0;
        for (int k = -R; k <= R; ++k) {
            const int sx = plain ? (x + k) : (int)ref_refl((int64_t)x + k, W);
            acc += w[k + R] * ref_fin(src[rowbase + (int64_t)sx * ch]);
        }
        tmp[e] = acc;
    }
    dst.assign(src.size(), 0.0);
    for (int64_t e = 0; e < n; ++e) {                     /* vertical pass */
        const int64_t pix = e / ch; const int ci = (int)(e - pix * ch);
        const int y = (int)(pix / W); const int x = (int)(pix - (int64_t)y * W);
        const bool plain = (y >= R && y + R <= H - 1);
        const int64_t colbase = ((int64_t)x) * ch + ci;
        double acc = 0.0;
        for (int k = -R; k <= R; ++k) {
            const int sy = plain ? (y + k) : (int)ref_refl((int64_t)y + k, H);
            acc += w[k + R] * ref_fin(tmp[(int64_t)sy * W * ch + colbase]);
        }
        dst[e] = acc;
    }
}

/* IEC 61966-2-1 sRGB EOTF -> D65 XYZ -> CIE Lab (L in [0,100]), FP64. */
static void ref_rgb_to_lab(double r, double g, double b, int lin, double& L, double& A, double& Bc) {
    auto dec = [](double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); };
    if (!lin) { r = ref_fin(dec(r)); g = ref_fin(dec(g)); b = ref_fin(dec(b)); }
    const double X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    const double Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    const double Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    const double eps = 216.0 / 24389.0, kappa = 24389.0 / 27.0;
    const double rx = X / 0.95047, ry = Y / 1.0, rz = Z / 1.08883;   /* D65 white */
    auto f = [&](double t) { return t > eps ? std::cbrt(t) : (kappa * t + 16.0) / 116.0; };
    const double fx = f(rx), fy = f(ry), fz = f(rz);
    L  = 116.0 * fy - 16.0;
    A  = 500.0 * (fx - fy);
    Bc = 200.0 * (fy - fz);
}

struct PgCfgRef { double sp, ps, thr, boost, blo, bhi; int gate, lin; };

static PgCfgRef pg_cfg_of(const FditPoreGraftConfig& c) {
    return PgCfgRef{ c.sigma_pore, c.pore_strength, c.defect_thresh, c.meso_boost,
                     c.b1_lo_mult, c.b1_hi_mult, c.bandpass_gate, c.input_is_linear };
}

/* Exact FP64 reference of fdit_pore_graft_rgb_f32 (mirrors device formula order incl. sanitize/clamp). */
static void ref_pore_graft(const std::vector<float>& orig, const std::vector<float>& ai,
                           const std::vector<float>* prot_opt, int W, int H,
                           const PgCfgRef& c, std::vector<double>& out) {
    const int64_t u = (int64_t)W * H;
    std::vector<double> so((size_t)u * 3), sa((size_t)u * 3);
    for (int64_t i = 0; i < u * 3; ++i) { so[i] = ref_fin(orig[i]); sa[i] = ref_fin(ai[i]); }

    /* Step 1: low-frequency split at sigma_pore + high-frequency extraction. */
    std::vector<double> lf_o, lf_a, hf_o((size_t)u * 3), hf_a((size_t)u * 3);
    ref_gauss(so, lf_o, W, H, 3, c.sp);
    ref_gauss(sa, lf_a, W, H, 3, c.sp);
    for (int64_t i = 0; i < u * 3; ++i) { hf_o[i] = so[i] - lf_o[i]; hf_a[i] = sa[i] - lf_a[i]; }

    /* Steps 2-3: change delta field (Band-1 Lab gate or RGB abs-diff gate) + meso smoothing/boost. */
    std::vector<double> delta((size_t)u), delta_meso((size_t)u);
    if (c.gate == 1) {
        const double slo = std::min(std::max(c.sp * c.blo, 0.8), 1.5);
        const double shi = std::min(std::max(c.sp * c.bhi, 8.0), 20.0);
        std::vector<double> lab_o((size_t)u * 3), lab_a((size_t)u * 3);
        for (int64_t i = 0; i < u; ++i) {
            ref_rgb_to_lab(so[3 * i], so[3 * i + 1], so[3 * i + 2], c.lin, lab_o[3 * i], lab_o[3 * i + 1], lab_o[3 * i + 2]);
            ref_rgb_to_lab(sa[3 * i], sa[3 * i + 1], sa[3 * i + 2], c.lin, lab_a[3 * i], lab_a[3 * i + 1], lab_a[3 * i + 2]);
        }
        std::vector<double> glo_o, ghi_o, glo_a, ghi_a;
        ref_gauss(lab_o, glo_o, W, H, 3, slo);
        ref_gauss(lab_o, ghi_o, W, H, 3, shi);
        ref_gauss(lab_a, glo_a, W, H, 3, slo);
        ref_gauss(lab_a, ghi_a, W, H, 3, shi);
        std::vector<double> p_b1((size_t)u * 3);
        for (int64_t i = 0; i < u * 3; ++i) p_b1[i] = (glo_o[i] - ghi_o[i]) * 0.01;
        for (int64_t i = 0; i < u; ++i) {
            double acc = 0.0;
            for (int ch_i = 0; ch_i < 3; ++ch_i) {
                const double d = ((glo_a[3 * i + ch_i] - ghi_a[3 * i + ch_i]) * 0.01) - p_b1[3 * i + ch_i];
                acc += d * d;
            }
            delta[i] = std::sqrt(acc + 1e-10);
        }
    } else {
        for (int64_t i = 0; i < u; ++i) {
            const double m0 = fabs(so[3 * i] - sa[3 * i]);
            const double m1 = fabs(so[3 * i + 1] - sa[3 * i + 1]);
            const double m2 = fabs(so[3 * i + 2] - sa[3 * i + 2]);
            delta[i] = std::max(m0, std::max(m1, m2));
        }
    }
    const double meso_sigma = std::max(2.5, c.sp * 2.0);
    ref_gauss(delta, delta_meso, W, H, 1, meso_sigma);
    for (int64_t i = 0; i < u; ++i) delta[i] = std::max(ref_fin(delta[i]), ref_fin(delta_meso[i]) * c.boost);

    /* Steps 4-5: smoothstep gate + high-frequency recombination + clamp + protect lock. */
    out.assign((size_t)u * 3, 0.0);
    const double lo = 0.5 * c.thr, hi = 1.5 * c.thr;
    const double inv_span = 1.0 / std::max(hi - lo, 1e-6);
    for (int64_t i = 0; i < u; ++i) {
        double t = (delta[i] - lo) * inv_span;
        t = ref_clamp01(t);
        const double m_cleaned = t * t * (3.0 - 2.0 * t);
        const double ks = (1.0 - m_cleaned) * c.ps;
        for (int ch_i = 0; ch_i < 3; ++ch_i) {
            const int64_t o = 3 * i + ch_i;
            const double hfb = hf_a[o] + ks * (hf_o[o] - hf_a[o]);
            double v = ref_clamp01(ref_fin(lf_a[o] + hfb));
            if (prot_opt) {
                const double p = ref_clamp01(ref_fin((*prot_opt)[i]));
                v = v * (1.0 - p) + so[o] * p;
            }
            out[o] = ref_fin(v);
        }
    }
}

/* Björn Ottosson exact Oklab forward/inverse in FP64 + sRGB codec + wrap_pi. */
static void ref_oklab_fwd(double r, double g, double b, double& L, double& A, double& Bc) {
    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double l_ = std::cbrt(l), m_ = std::cbrt(m), s_ = std::cbrt(s);
    L  = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    A  = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    Bc = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
}

static void ref_oklab_inv(double L, double A, double Bc, double& r, double& g, double& b) {
    const double l_ = L + 0.3963377774 * A + 0.2158037573 * Bc;
    const double m_ = L - 0.1055613458 * A - 0.0638541728 * Bc;
    const double s_ = L - 0.0894841775 * A - 1.291485548 * Bc;
    const double l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    b = -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s;
}

static double ref_wrap_pi(double x) {
    while (x > M_PI) x -= 2.0 * M_PI;
    while (x < -M_PI) x += 2.0 * M_PI;
    return x;
}

static double ref_srgb_decode(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
static double ref_srgb_encode(double c) { return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055; }

/* COFb gate weight w = C_eff^n / (C_eff^n + sigma^n) evaluated in the stable device form. */
static double ref_cofb_w(double C_eff, double n, double sigma) {
    const double r = C_eff / sigma;
    return (r > 0.0) ? (1.0 / (1.0 + std::pow(r, -n))) : 0.0;
}

/* Exact FP64 reference of one cf_k_mix pixel (w_mode: <0 auto, 0 force linear, 1 force polar). */
template <typename T>
static void ref_cofb_pixel(const T a[3], const T b[3], double t, double n, double sigma,
                           int lin, int w_mode, double out[3]) {
    if (!(t > 0.0)) {                                  /* t <= 0 or NaN -> copy A (sanitized) */
        for (int i = 0; i < 3; ++i) out[i] = ref_fin(a[i]);
        return;
    }
    if (t >= 1.0) {                                    /* t >= 1 -> copy B (sanitized) */
        for (int i = 0; i < 3; ++i) out[i] = ref_fin(b[i]);
        return;
    }
    const double tc = t;
    double ar = ref_fin(a[0]), ag = ref_fin(a[1]), ab = ref_fin(a[2]);
    double br = ref_fin(b[0]), bg = ref_fin(b[1]), bb = ref_fin(b[2]);
    if (!lin) {
        ar = ref_fin(ref_srgb_decode(ar)); ag = ref_fin(ref_srgb_decode(ag)); ab = ref_fin(ref_srgb_decode(ab));
        br = ref_fin(ref_srgb_decode(br)); bg = ref_fin(ref_srgb_decode(bg)); bb = ref_fin(ref_srgb_decode(bb));
    }
    double La, Aa, Ba, Lb, Ab, Bb;
    ref_oklab_fwd(ar, ag, ab, La, Aa, Ba);
    ref_oklab_fwd(br, bg, bb, Lb, Ab, Bb);
    const double L_lin = La + tc * (Lb - La);
    const double a_lin = Aa + tc * (Ab - Aa);
    const double b_lin = Ba + tc * (Bb - Ba);
    const double Ca = std::hypot(Aa, Ba), Cb = std::hypot(Ab, Bb);
    const double ha = std::atan2(Ba, Aa), hb = std::atan2(Bb, Ab);
    const double dh = ref_wrap_pi(hb - ha);
    const double C_pol = Ca + tc * (Cb - Ca);
    const double h_pol = ha + tc * dh;
    const double a_pol = C_pol * std::cos(h_pol), b_pol = C_pol * std::sin(h_pol);
    const double Ce = std::min(Ca, Cb);
    const double w = (w_mode < 0) ? ref_cofb_w(Ce, n, sigma) : (w_mode == 1 ? 1.0 : 0.0);
    const double a_out = w * a_pol + (1.0 - w) * a_lin;
    const double b_out = w * b_pol + (1.0 - w) * b_lin;
    double rr, gg, bb2;
    ref_oklab_inv(L_lin, a_out, b_out, rr, gg, bb2);
    rr = ref_clamp01(ref_fin(rr)); gg = ref_clamp01(ref_fin(gg)); bb2 = ref_clamp01(ref_fin(bb2));
    if (!lin) { rr = ref_fin(ref_srgb_encode(rr)); gg = ref_fin(ref_srgb_encode(gg)); bb2 = ref_fin(ref_srgb_encode(bb2)); }
    out[0] = rr; out[1] = gg; out[2] = bb2;
}

/* ================================================================== */
/* a) Default config + workspace query                                 */
/* ================================================================== */

static void test_default_config_and_workspace() {
    FditPoreGraftConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));               /* poison then verify defaults overwrite all */
    fdit_pore_graft_default_config(&cfg);
    CHECK(cfg.sigma_pore == 1.8f && cfg.pore_strength == 0.85f && cfg.defect_thresh == 0.045f
          && cfg.meso_boost == 1.35f && cfg.bandpass_gate == 1 && cfg.input_is_linear == 0
          && cfg.b1_lo_mult == 0.56f && cfg.b1_hi_mult == 7.8f, "default config values");
    fdit_pore_graft_default_config(nullptr);            /* NULL-safe no-op */
    ++g_pass;

    const int64_t wb1 = fdit_pore_graft_workspace_bytes(64, 48, 1);
    const int64_t wb0 = fdit_pore_graft_workspace_bytes(64, 48, 0);
    CHECK(wb1 > 0 && wb1 == wb0, "workspace bytes positive and gate-independent");
    CHECK(fdit_pore_graft_workspace_bytes(0, 48, 1) == -2, "workspace W<=0 -> -2");
    CHECK(fdit_pore_graft_workspace_bytes(64, 0, 1) == -2, "workspace H<=0 -> -2");
    CHECK(fdit_pore_graft_workspace_bytes(64, 48, 2) == -2, "workspace bad gate -> -2");
    CHECK(fdit_pore_graft_workspace_bytes(-7, 48, 1) == -2, "workspace negative W -> -2");

    static_assert(sizeof(FditPoreGraftConfig) == 32, "config sizeof");
    static_assert(alignof(FditPoreGraftConfig) == 4, "config alignof");
}

/* ================================================================== */
/* a) Pore graft CPU FP64 reference parity                             */
/* ================================================================== */

static void run_pore_case(cudaStream_t stream, int W, int H, const FditPoreGraftConfig& cfg,
                          bool with_protect, const char* label) {
    const size_t u = (size_t)W * H;
    std::vector<float> hOrig = lcg_texture(W, H, 0xC0FFEEu + (uint32_t)(u & 0xFFFF));
    /* Simulated AI image: global exposure shift + smooth blemish blob (Band-1 gate target). */
    std::vector<float> hAi(u * 3);
    for (size_t i = 0; i < u; ++i) {
        const int y = (int)(i / W), x = (int)(i % W);
        const double cx = (double)x / (double)(W > 1 ? W - 1 : 1), cy = (double)y / (double)(H > 1 ? H - 1 : 1);
        const double bx = cx - 0.62, by = cy - 0.38;
        const double blob = 0.30 * std::exp(-(bx * bx + by * by) / (2.0 * 0.13 * 0.13));
        for (int ch_i = 0; ch_i < 3; ++ch_i) {
            hAi[3 * i + ch_i] = (float)ref_clamp01(hOrig[3 * i + ch_i] * 1.08 + blob * (ch_i == 0 ? 1.0 : 0.4));
        }
    }
    std::vector<float> hProt;
    if (with_protect) {                                  /* hard-lock patch + fractional band */
        hProt.assign(u, 0.0f);
        for (size_t i = 0; i < u; ++i) {
            const int y = (int)(i / W), x = (int)(i % W);
            /* Lock (0,0) too: the x%17==3 && y%13==5 pattern never fires on tiny images
             * (e.g. 5x5 has no y==5), which would leave locked==0 and mask the lock check. */
            if ((x == 0 && y == 0) || (x % 17 == 3 && y % 13 == 5)) hProt[i] = 1.0f;  /* exact lock pixels */
            else if ((x + y) % 29 == 0) hProt[i] = 0.5f;             /* fractional blend */
        }
    }

    float *dO = dev_alloc_bytes(u * 3 * sizeof(float));
    float *dA = dev_alloc_bytes(u * 3 * sizeof(float));
    float *dOut = dev_alloc_bytes(u * 3 * sizeof(float));
    float *dProt = with_protect ? dev_alloc_bytes(u * sizeof(float)) : nullptr;
    const int64_t ws_need = fdit_pore_graft_workspace_bytes(W, H, cfg.bandpass_gate);
    void* dWs = nullptr;
    CHECK(ws_need > 0 && cudaMalloc(&dWs, (size_t)ws_need) == cudaSuccess, "pore case workspace alloc");
    if (!dO || !dA || !dOut || (with_protect && !dProt) || !dWs) {
        if (dO) cudaFree(dO);
        if (dA) cudaFree(dA);
        if (dOut) cudaFree(dOut);
        if (dProt) cudaFree(dProt);
        if (dWs) cudaFree(dWs);
        return;
    }
    upload_f32(dO, hOrig); upload_f32(dA, hAi);
    if (with_protect) upload_f32(dProt, hProt);

    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dProt, dOut, dWs, ws_need, W, H, &cfg, stream) == 0, label);
    cudaStreamSynchronize(stream);

    std::vector<double> ref;
    ref_pore_graft(hOrig, hAi, with_protect ? &hProt : nullptr, W, H, pg_cfg_of(cfg), ref);

    std::vector<float> hOut;
    download_f32(hOut, dOut, u * 3);
    CHECK(scan_all_finite(hOut.data(), u * 3), "pore outputs finite");

    double max_err = 0.0;
    for (size_t i = 0; i < u * 3; ++i) max_err = std::max(max_err, fabs((double)hOut[i] - ref[i]));
    char buf[160]; std::snprintf(buf, sizeof(buf), "%s parity max_err<2e-3", label);
    CHECK_NEAR(max_err, 0.0, 2e-3, buf);

    if (with_protect) {                                  /* protect==1 pixels lock bitwise to orig */
        size_t locked = 0; bool all_locked = true;
        for (size_t i = 0; i < u; ++i) {
            if (hProt[i] == 1.0f) {
                ++locked;
                for (int ch_i = 0; ch_i < 3; ++ch_i) {
                    uint32_t a_bits, b_bits;
                    std::memcpy(&a_bits, &hOut[3 * i + ch_i], sizeof(a_bits));
                    std::memcpy(&b_bits, &hOrig[3 * i + ch_i], sizeof(b_bits));
                    if (a_bits != b_bits) all_locked = false;
                }
            }
        }
        CHECK(locked > 0 && all_locked, "protect mask locks pixels bitwise to orig");
    }

    /* Exact in-place d_out == d_ai aliasing must match the out-of-place run bitwise. */
    const std::vector<float> hRefCopy = hOut;            /* copy reference result first */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dProt, dA, dWs, ws_need, W, H, &cfg, stream) == 0, "in-place out==ai rc");
    cudaStreamSynchronize(stream);
    std::vector<float> hIp;
    download_f32(hIp, dA, u * 3);                        /* read back through the aliased buffer */
    CHECK(std::memcmp(hIp.data(), hRefCopy.data(), u * 3 * sizeof(float)) == 0,
          "in-place out==ai bitwise matches out-of-place");

    cudaFree(dO); cudaFree(dA); cudaFree(dOut); cudaFree(dProt); cudaFree(dWs);
}

static void test_pore_parity(cudaStream_t stream) {
    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    run_pore_case(stream, 97, 65, cfg, true, "pore default gate=1 sRGB + protect");

    cfg.bandpass_gate = 0;
    run_pore_case(stream, 97, 65, cfg, false, "pore gate=0 RGB path");
    cfg.bandpass_gate = 1;

    cfg.input_is_linear = 1;
    run_pore_case(stream, 64, 48, cfg, true, "pore linear mode");
    cfg.input_is_linear = 0;

    /* Extreme in-range cfg: sigma=8 (R=24), b1 mult extremes (s_hi clamps to 20 -> R=60 taps),
       boost=4, thr=1e-4 exercises both saturated gate regimes. */
    FditPoreGraftConfig ex = cfg;
    ex.sigma_pore = 8.0f; ex.pore_strength = 1.0f; ex.defect_thresh = 1e-4f; ex.meso_boost = 4.0f;
    ex.b1_lo_mult = 2.0f; ex.b1_hi_mult = 16.0f;
    run_pore_case(stream, 33, 29, ex, false, "pore extreme cfg");

    /* Tiny images exercise BORDER_REFLECT_101 folding for W/H below any radius. */
    const int tinyW[] = { 1, 2, 5 }, tinyH[] = { 1, 3, 5 };
    for (int k = 0; k < 3; ++k) {
        FditPoreGraftConfig tc = cfg; tc.sigma_pore = 6.0f;   /* force large R on tiny dims */
        run_pore_case(stream, tinyW[k], tinyH[k], tc, k == 2 ? true : false, "pore tiny reflect");
    }
}

/* ================================================================== */
/* b) COFb OKLCH <-> Oklab invariants                                  */
/* ================================================================== */

static void run_cofb_case(cudaStream_t stream, int W, int H, const std::vector<float>& Aimg,
                          const std::vector<float>& Bimg, double t_scalar, double n_exp,
                          double sig_exp, int lin, const char* label) {
    const size_t u = (size_t)W * H;
    float *dA = dev_alloc_bytes(u * 3 * sizeof(float));
    float *dB = dev_alloc_bytes(u * 3 * sizeof(float));
    float *dO = dev_alloc_bytes(u * 3 * sizeof(float));
    if (!dA || !dB || !dO) { if (dA) cudaFree(dA); if (dB) cudaFree(dB); if (dO) cudaFree(dO); return; }
    upload_f32(dA, Aimg); upload_f32(dB, Bimg);
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, (float)t_scalar, (float)n_exp,
                                      (float)sig_exp, lin, stream) == 0, label);
    cudaStreamSynchronize(stream);

    std::vector<float> hO;
    download_f32(hO, dO, u * 3);
    CHECK(scan_all_finite(hO.data(), u * 3), "cofb outputs finite");

    double max_err = 0.0;
    for (size_t i = 0; i < u; ++i) {
        double out[3];
        ref_cofb_pixel(&Aimg[3 * i], &Bimg[3 * i], t_scalar, n_exp, sig_exp, lin, -1, out);
        for (int c = 0; c < 3; ++c) max_err = std::max(max_err, fabs((double)hO[3 * i + c] - out[c]));
    }
    char buf[160]; std::snprintf(buf, sizeof(buf), "%s parity max_err<2e-3", label);
    CHECK_NEAR(max_err, 0.0, 2e-3, buf);

    cudaFree(dA); cudaFree(dB); cudaFree(dO);
}

static void test_cofb_invariants(cudaStream_t stream) {
    const int W = 41, H = 29;
    const size_t u = (size_t)W * H;

    /* --- t=0 / t=1 exact endpoint invariants (bitwise), incl. out-of-range clamp semantics --- */
    {
        std::vector<float> Aimg = lcg_texture(W, H, 0xBEEFu), Bimg = lcg_texture(W, H, 0xFEEDu);
        float *dA = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dB = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dO = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dT = dev_alloc_bytes(u * sizeof(float));
        CHECK(dA && dB && dO && dT, "endpoint alloc");
        if (!dA || !dB || !dO || !dT) { if (dA) cudaFree(dA); if (dB) cudaFree(dB); if (dO) cudaFree(dO); if (dT) cudaFree(dT); return; }
        upload_f32(dA, Aimg); upload_f32(dB, Bimg);

        struct Case { double t; bool want_a; const char* name; };
        const Case cases[] = { { 0.0, true, "t=0" }, { -0.5, true, "t<0" }, { -1e9, true, "t=-huge" },
                               { 1.0, false, "t=1" }, { 4.0, false, "t>1" }, { 1e9, false, "t=+huge" } };
        for (const auto& cs : cases) {
            CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, (float)cs.t, 4.0f, 0.1f, 1, stream) == 0, cs.name);
            cudaStreamSynchronize(stream);
            std::vector<float> hO; download_f32(hO, dO, u * 3);
            const std::vector<float>& want = cs.want_a ? Aimg : Bimg;
            CHECK(std::memcmp(hO.data(), want.data(), u * 3 * sizeof(float)) == 0, cs.name);
        }

        /* t-map path with clamped extremes: t<=0 -> copy A bitwise, t>=1 -> copy B bitwise. */
        std::vector<float> hT(u);
        for (size_t i = 0; i < u; ++i) hT[i] = (i % 3 == 0) ? -2.0f : ((i % 3 == 1) ? 7.0f : 0.5f);
        upload_f32(dT, hT);
        CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, dT, dO, W, H, 999.0f /*ignored*/, 4.0f, 0.1f, 1, stream) == 0, "tmap rc");
        cudaStreamSynchronize(stream);
        std::vector<float> hO; download_f32(hO, dO, u * 3);
        bool tmap_ok = true;
        for (size_t i = 0; i < u; ++i) {
            if (hT[i] == 0.5f) continue;                        /* interior mix pixel: not an endpoint copy */
            const std::vector<float>& src = (hT[i] <= 0.0f) ? Aimg : Bimg;   /* t=7 -> B branch */
            for (int c = 0; c < 3; ++c) {
                uint32_t ab, bb; std::memcpy(&ab, &hO[3 * i + c], sizeof(ab)); std::memcpy(&bb, &src[3 * i + c], sizeof(bb));
                if (ab != bb) tmap_ok = false;
            }
        }
        CHECK(tmap_ok, "t-map endpoint clamp bitwise (t<=0 -> A, t>=1 -> B)");

        /* In-place aliasing: out==A and out==B match the FP64 reference at t=0.5. */
        CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dA, W, H, 0.5f, 4.0f, 0.1f, 1, stream) == 0, "in-place out==A rc");
        cudaStreamSynchronize(stream);
        std::vector<float> hIpA; download_f32(hIpA, dA, u * 3);
        double ip_err = 0.0;
        for (size_t i = 0; i < u; ++i) {
            double out[3]; ref_cofb_pixel(&Aimg[3 * i], &Bimg[3 * i], 0.5, 4.0, 0.1, 1, -1, out);
            for (int c = 0; c < 3; ++c) ip_err = std::max(ip_err, fabs((double)hIpA[3 * i + c] - out[c]));
        }
        CHECK_NEAR(ip_err, 0.0, 2e-3, "in-place out==A parity");

        /* Restore pristine A then run in-place out==B from a separate buffer holding a copy of B. */
        upload_f32(dA, Aimg);
        float* dSave = dev_alloc_bytes(u * 3 * sizeof(float));
        CHECK(dSave != nullptr, "in-place out==B alloc");
        if (dSave) {
            upload_f32(dSave, Bimg);                    /* dSave holds a pristine copy of B */
            CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dSave, nullptr, dSave, W, H, 0.5f, 4.0f, 0.1f, 1, stream) == 0, "in-place out==B rc");
            cudaStreamSynchronize(stream);
            std::vector<float> hIpB; download_f32(hIpB, dSave, u * 3);
            double ip_err_b = 0.0;
            for (size_t i = 0; i < u; ++i) {
                double out[3]; ref_cofb_pixel(&Aimg[3 * i], &Bimg[3 * i], 0.5, 4.0, 0.1, 1, -1, out);
                for (int c = 0; c < 3; ++c) ip_err_b = std::max(ip_err_b, fabs((double)hIpB[3 * i + c] - out[c]));
            }
            CHECK_NEAR(ip_err_b, 0.0, 2e-3, "in-place out==B parity");
            cudaFree(dSave);
        }

        cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dT);
    }

    /* --- Neutral grey -> color: w collapses to ~0 => exact linear-Oklab lerp fallback --- */
    {
        const double g_lin = std::pow((0.5 + 0.055) / 1.055, 2.4);      /* sRGB mid-grey in linear */
        std::vector<float> Aimg(u * 3), Bimg(u * 3);
        for (size_t i = 0; i < u; ++i) {
            Aimg[3 * i] = (float)g_lin; Aimg[3 * i + 1] = (float)g_lin; Aimg[3 * i + 2] = (float)g_lin;
            Bimg[3 * i]     = ((i * 37) % 251) / 250.0f;                 /* varied saturated colors */
            Bimg[3 * i + 1] = ((i * 91) % 251) / 250.0f;
            Bimg[3 * i + 2] = ((i * 17) % 251) / 250.0f;
        }
        float *dA = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dB = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dO = dev_alloc_bytes(u * 3 * sizeof(float));
        CHECK(dA && dB && dO, "grey alloc");
        if (!dA || !dB || !dO) { if (dA) cudaFree(dA); if (dB) cudaFree(dB); if (dO) cudaFree(dO); return; }
        upload_f32(dA, Aimg); upload_f32(dB, Bimg);

        double worst_lin_err = 0.0, worst_bow = -1.0;
        for (int step = 1; step < 16; ++step) {                          /* interior t sweep */
            const double t = step / 16.0;
            CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, (float)t, 6.0f, 0.05f, 1, stream) == 0, "grey sweep rc");
            cudaStreamSynchronize(stream);
            std::vector<float> hO; download_f32(hO, dO, u * 3);
            for (size_t i = 0; i < u; ++i) {
                double lin_ref[3], got[3];
                ref_cofb_pixel(&Aimg[3 * i], &Bimg[3 * i], t, 6.0, 0.05, 1, 0, lin_ref);   /* w=0 linear */
                for (int c = 0; c < 3; ++c) { got[c] = hO[3 * i + c]; worst_lin_err = std::max(worst_lin_err, fabs(got[c] - lin_ref[c])); }
                /* zero chroma bow: output Oklab chroma never exceeds endpoint max chroma (+eps). */
                double L_, A_, B_; ref_oklab_fwd(got[0], got[1], got[2], L_, A_, B_);
                const double Ca = std::hypot(A_, B_);
                double La2, Aa2, Ba2, Lb2, Ab2, Bb2;
                ref_oklab_fwd(Aimg[3 * i], Aimg[3 * i + 1], Aimg[3 * i + 2], La2, Aa2, Ba2);
                ref_oklab_fwd(Bimg[3 * i], Bimg[3 * i + 1], Bimg[3 * i + 2], Lb2, Ab2, Bb2);
                const double c_max = std::max(std::hypot(Aa2, Ba2), std::hypot(Ab2, Bb2));
                worst_bow = std::max(worst_bow, Ca - c_max);
            }
        }
        CHECK_NEAR(worst_lin_err, 0.0, 1e-4, "neutral grey falls back to exact linear-Oklab lerp");
        CHECK(worst_bow <= 1e-3, "neutral grey path has zero chroma bow / zero hue jump");

        cudaFree(dA); cudaFree(dB); cudaFree(dO);
    }

    /* --- Blue -> yellow smoothness: dense t sweep parity vs the exact continuous reference --- */
    {
        std::vector<float> Aimg(u * 3), Bimg(u * 3);
        for (size_t i = 0; i < u; ++i) {                                /* structured gradients */
            const int y = (int)(i / W), x = (int)(i % W);
            Aimg[3 * i]     = (float)(0.04 + 0.10 * ((x * 7 + y * 3) % 97) / 96.0);
            Aimg[3 * i + 1] = (float)(0.18 + 0.25 * ((x * 5 + y * 11) % 89) / 88.0);
            Aimg[3 * i + 2] = (float)(0.55 + 0.30 * ((x * 3 + y * 7) % 83) / 82.0);
            Bimg[3 * i]     = (float)(0.70 + 0.25 * ((x * 11 + y * 5) % 79) / 78.0);
            Bimg[3 * i + 1] = (float)(0.65 + 0.28 * ((x * 3 + y * 13) % 71) / 70.0);
            Bimg[3 * i + 2] = (float)(0.10 + 0.15 * ((x * 7 + y * 2) % 67) / 66.0);
        }
        float *dA = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dB = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dO = dev_alloc_bytes(u * 3 * sizeof(float));
        CHECK(dA && dB && dO, "by alloc");
        if (!dA || !dB || !dO) { if (dA) cudaFree(dA); if (dB) cudaFree(dB); if (dO) cudaFree(dO); return; }
        upload_f32(dA, Aimg); upload_f32(dB, Bimg);

        double worst = 0.0;
        for (int step = 1; step < 16; ++step) {
            const double t = step / 16.0;
            CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, (float)t, 4.0f, 0.1f, 1, stream) == 0, "by sweep rc");
            cudaStreamSynchronize(stream);
            std::vector<float> hO; download_f32(hO, dO, u * 3);
            for (size_t i = 0; i < u; ++i) {
                double out[3]; ref_cofb_pixel(&Aimg[3 * i], &Bimg[3 * i], t, 4.0, 0.1, 1, -1, out);
                for (int c = 0; c < 3; ++c) worst = std::max(worst, fabs((double)hO[3 * i + c] - out[c]));
            }
        }
        CHECK_NEAR(worst, 0.0, 2e-3, "blue->yellow smooth continuous-path parity");

        cudaFree(dA); cudaFree(dB); cudaFree(dO);
    }

    /* --- Monotonicity of w(C) in sigma and n via distance-to-reference ordering --- */
    {
        /* Magenta -> teal pair: fully in-gamut across the whole (t,w) grid with strong w separation. */
        const double mA[3] = { 0.60, 0.10, 0.45 }, mB[3] = { 0.15, 0.55, 0.35 };
        std::vector<float> Aimg(u * 3), Bimg(u * 3);
        for (size_t i = 0; i < u; ++i) {
            for (int c = 0; c < 3; ++c) { Aimg[3 * i + c] = (float)mA[c]; Bimg[3 * i + c] = (float)mB[c]; }
        }
        float *dA = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dB = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dO = dev_alloc_bytes(u * 3 * sizeof(float));
        CHECK(dA && dB && dO, "monit alloc");
        if (!dA || !dB || !dO) { if (dA) cudaFree(dA); if (dB) cudaFree(dB); if (dO) cudaFree(dO); return; }
        upload_f32(dA, Aimg); upload_f32(dB, Bimg);

        auto dist = [](const float* x, const double* r) {
            double s = 0.0; for (int c = 0; c < 3; ++c) { const double d = (double)x[c] - r[c]; s += d * d; } return sqrt(s);
        };
        /* Host-side reference extremes at t=0.5 (w forced to polar / linear). */
        double pol_ref[3], lin_ref[3];
        ref_cofb_pixel(mA, mB, 0.5, 4.0, 0.1, 1, 1, pol_ref);
        ref_cofb_pixel(mA, mB, 0.5, 4.0, 0.1, 1, 0, lin_ref);

        /* Exact expected weights from the FP64 formula for the actual endpoint chroma. */
        double La2, Aa2, Ba2, Lb2, Ab2, Bb2;
        ref_oklab_fwd(mA[0], mA[1], mA[2], La2, Aa2, Ba2);
        ref_oklab_fwd(mB[0], mB[1], mB[2], Lb2, Ab2, Bb2);
        const double Ce = std::min(std::hypot(Aa2, Ba2), std::hypot(Ab2, Bb2));

        /* sigma monotonicity (n fixed): smaller sigma -> larger w -> closer to polar reference. */
        const double sig_lo = 0.05, sig_hi = 0.30;
        const double w_sig_lo = ref_cofb_w(Ce, 4.0, sig_lo), w_sig_hi = ref_cofb_w(Ce, 4.0, sig_hi);
        CHECK(w_sig_lo > w_sig_hi + 0.5, "sigma-monotonicity setup well separated");
        float o_lo[3], o_hi[3];
        CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 4.0f, (float)sig_lo, 1, stream) == 0, "monit sig lo rc");
        cudaStreamSynchronize(stream); { std::vector<float> h; download_f32(h, dO, u * 3); for (int c = 0; c < 3; ++c) o_lo[c] = h[c]; }
        CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 4.0f, (float)sig_hi, 1, stream) == 0, "monit sig hi rc");
        cudaStreamSynchronize(stream); { std::vector<float> h; download_f32(h, dO, u * 3); for (int c = 0; c < 3; ++c) o_hi[c] = h[c]; }
        CHECK(dist(o_lo, pol_ref) < dist(o_lo, lin_ref) - 1e-3 && dist(o_hi, lin_ref) < dist(o_hi, pol_ref) - 1e-3,
              "w decreases monotonically with sigma (GPU ordering matches FP64 formula)");

        /* n monotonicity (sigma fixed below C_eff): larger n -> larger w -> closer to polar reference. */
        const double n_lo = 1.0, n_hi = 6.0;
        const double w_n_lo = ref_cofb_w(Ce, n_lo, 0.03), w_n_hi = ref_cofb_w(Ce, n_hi, 0.03);
        CHECK(w_n_hi > w_n_lo + 0.15, "n-monotonicity setup well separated");
        float on_lo[3], on_hi[3];
        CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, (float)n_lo, 0.03f, 1, stream) == 0, "monit n lo rc");
        cudaStreamSynchronize(stream); { std::vector<float> h; download_f32(h, dO, u * 3); for (int c = 0; c < 3; ++c) on_lo[c] = h[c]; }
        CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, (float)n_hi, 0.03f, 1, stream) == 0, "monit n hi rc");
        cudaStreamSynchronize(stream); { std::vector<float> h; download_f32(h, dO, u * 3); for (int c = 0; c < 3; ++c) on_hi[c] = h[c]; }
        CHECK(dist(on_hi, pol_ref) < dist(on_lo, pol_ref) - 1e-4 && dist(on_hi, lin_ref) > dist(on_lo, lin_ref) + 1e-4,
              "w increases monotonically with n (GPU ordering matches FP64 formula)");

        cudaFree(dA); cudaFree(dB); cudaFree(dO);
    }

    /* --- Parity grid across (n, sigma, t) in both color modes + t-map driven run --- */
    {
        std::vector<float> Aimg = lcg_texture(W, H, 0x5EEDu), Bimg = lcg_texture(W, H, 0xADD1u);
        const double ns[] = { 1.0, 4.0, 12.0 };
        const double sigs[] = { 2e-4, 5e-3, 5e-2, 0.3, 0.5 };
        const double ts[] = { 0.05, 0.25, 0.5, 0.75, 0.95 };
        for (int lin = 1; lin >= 0; --lin) {
            for (double nn : ns) {
                for (double ss : sigs) {
                    for (double tt : ts) {
                        char label[96];
                        std::snprintf(label, sizeof(label), "cofb grid lin=%d n=%.0f sig=%.3g t=%.2f", lin, nn, ss, tt);
                        run_cofb_case(stream, W, H, Aimg, Bimg, tt, nn, ss, lin, label);
                    }
                }
            }
        }
    }

    /* --- t-map driven parity at one interior setting (sRGB mode) --- */
    {
        std::vector<float> Aimg = lcg_texture(W, H, 0x5EEDu), Bimg = lcg_texture(W, H, 0xADD1u);
        std::vector<float> hT(u);
        uint32_t s = 7;
        for (size_t i = 0; i < u; ++i) { s = s * 1664525u + 1013904223u; hT[i] = (float)((s >> 8) & 0xFFFFFFu) / 16777215.0f; }
        float *dA = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dB = dev_alloc_bytes(u * 3 * sizeof(float));
        float *dT = dev_alloc_bytes(u * sizeof(float));
        float *dO = dev_alloc_bytes(u * 3 * sizeof(float));
        CHECK(dA && dB && dT && dO, "tmap parity alloc");
        if (!dA || !dB || !dT || !dO) { if (dA) cudaFree(dA); if (dB) cudaFree(dB); if (dT) cudaFree(dT); if (dO) cudaFree(dO); return; }
        upload_f32(dA, Aimg); upload_f32(dB, Bimg); upload_f32(dT, hT);
        CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, dT, dO, W, H, -123.0f /*ignored*/, 4.0f, 0.1f, 0, stream) == 0, "tmap parity rc");
        cudaStreamSynchronize(stream);
        std::vector<float> hO; download_f32(hO, dO, u * 3);
        double worst = 0.0;
        for (size_t i = 0; i < u; ++i) {
            double out[3]; ref_cofb_pixel(&Aimg[3 * i], &Bimg[3 * i], hT[i], 4.0, 0.1, 0, -1, out);
            for (int c = 0; c < 3; ++c) worst = std::max(worst, fabs((double)hO[3 * i + c] - out[c]));
        }
        CHECK_NEAR(worst, 0.0, 2e-3, "t-map driven parity");
        cudaFree(dA); cudaFree(dB); cudaFree(dT); cudaFree(dO);
    }
}

/* ================================================================== */
/* c) Fail-closed edge cases                                           */
/* ================================================================== */

static void test_fail_closed(cudaStream_t stream) {
    const int W = 16, H = 12; const size_t u = (size_t)W * H;
    const size_t rgb_b = u * 3 * sizeof(float);
    std::vector<float> img = lcg_texture(W, H, 99);

    float *dO = dev_alloc_bytes(rgb_b), *dA = dev_alloc_bytes(rgb_b), *dB = dev_alloc_bytes(rgb_b);
    float *dP = dev_alloc_bytes(u * sizeof(float)), *dT = dev_alloc_bytes(u * sizeof(float));
    const int64_t ws_need = fdit_pore_graft_workspace_bytes(W, H, 1);
    void* dWs = nullptr; cudaMalloc(&dWs, (size_t)ws_need);
    CHECK(dO && dA && dB && dP && dT && dWs, "fail-closed alloc");
    if (!dO || !dA || !dB || !dP || !dT || !dWs) return;
    std::vector<float> hProt(u);
    for (size_t i = 0; i < u; ++i) hProt[i] = ((i * 37) % 97) / 96.0f;   /* protect map in [0,1] */
    upload_f32(dA, img); upload_f32(dB, img); upload_f32(dP, hProt);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);

    /* --- pore graft NULL -> -1 --- */
    CHECK(fdit_pore_graft_rgb_f32(nullptr, dB, dP, dO, dWs, ws_need, W, H, &cfg, stream) == -1, "pg null orig");
    CHECK(fdit_pore_graft_rgb_f32(dA, nullptr, dP, dO, dWs, ws_need, W, H, &cfg, stream) == -1, "pg null ai");
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, dP, nullptr, dWs, ws_need, W, H, &cfg, stream) == -1, "pg null out");
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, dP, dO, nullptr, ws_need, W, H, &cfg, stream) == -1, "pg null workspace");
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, dP, dO, dWs, ws_need, W, H, nullptr, stream) == -1, "pg null cfg");

    /* --- pore graft bad dims / gate / cfg -> -2 --- */
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, 0, H, &cfg, stream) == -2, "pg W<=0");
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, -3, &cfg, stream) == -2, "pg H<=0");
    { FditPoreGraftConfig c2 = cfg; c2.bandpass_gate = 7;
      CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &c2, stream) == -2, "pg bad gate flag"); }
    { FditPoreGraftConfig c2 = cfg; c2.sigma_pore = 0.5f;   /* below [0.6,8] */
      CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &c2, stream) == -2, "pg sigma out of range"); }

    { FditPoreGraftConfig c2 = cfg; c2.pore_strength = NAN;
      CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &c2, stream) == -2, "pg non-finite cfg"); }
    { FditPoreGraftConfig c2 = cfg; c2.b1_hi_mult = 1.0f;
      CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &c2, stream) == -2, "pg b1_hi_mult out of range"); }

    /* --- insufficient workspace -> -2 --- */
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need - 1, W, H, &cfg, stream) == -2,
          "pg insufficient ws");

    /* --- misalignment -> -2 (one-byte-shifted pointers; never dereferenced on rejection) --- */
    {
        float* mis = reinterpret_cast<float*>(reinterpret_cast<char*>(dA) + 1);
        CHECK(fdit_pore_graft_rgb_f32(mis, dB, nullptr, dO, dWs, ws_need, W, H, &cfg,
                                      stream) == -2,
              "pg misaligned orig");
    }
    {
        void* mis_ws = reinterpret_cast<void*>(reinterpret_cast<char*>(dWs) + 4);  /* breaks 256B rule */
        CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, mis_ws, ws_need, W, H,
                                      &cfg, stream) == -2,
              "pg misaligned workspace");
    }

    /* --- partial overlap -> -2 (out aliases orig offset by one pixel) --- */
    {
        float* out_partial = dA + 3;
        CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, out_partial, dWs, ws_need, W,
                                      H, &cfg, stream) == -2,
              "pg partial overlap");
    }

    /* --- cross-size alias rejection -> -2 (d_out == d_protect races 3ch write vs 1ch read) --- */
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, dO, dO, dWs, ws_need, W, H, &cfg, stream) == -2,
          "pg out==protect cross-size alias");
    CHECK(fdit_pore_graft_rgb_f32(dO, dB, dO, dO, dWs, ws_need, W, H, &cfg, stream) == -2,
          "pg orig==protect cross-size alias");

    /* --- workspace overlap rejection -> -2 --- */
    CHECK(fdit_pore_graft_rgb_f32(reinterpret_cast<float*>(dWs), dB, nullptr, dO, dWs,
                                  ws_need, W, H, &cfg, stream) == -2,
          "pg orig overlaps workspace");
    {
        float* out_in_ws = reinterpret_cast<float*>(reinterpret_cast<char*>(dWs) + 512);
        CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, out_in_ws, dWs, ws_need, W,
                                      H, &cfg, stream) == -2,
              "pg out overlaps workspace");
    }

    /* --- COFb cross-size alias rejection -> -2 (d_out == t-map races 3ch vs 1ch) --- */
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, reinterpret_cast<const float*>(dO), dO,
                                      W, H, 0.5f, 4.0f, 0.1f, 1, stream) == -2,
          "cofb out==tmap cross-size alias");

    /* --- COFb NULL -> -1 and bad params -> -2 --- */
    CHECK(fdit_cofb_oklch_mix_rgb_f32(nullptr, dB, nullptr, dO, W, H, 0.5f, 4.0f, 0.1f, 1,
                                      stream) == -1,
          "cofb null A");
    const int Wz = 0, Hz = 4;
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, nullptr, nullptr, dO, W, H, 0.5f, 4.0f, 0.1f, 1,
                                      stream) == -1,
          "cofb null B");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, nullptr, W, H, 0.5f, 4.0f, 0.1f, 1,
                                      stream) == -1,
          "cofb null out");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 4.0f, 0.1f, 2,
                                      stream) == -2,
          "cofb bad lin flag");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, NAN, 4.0f, 0.1f, 1,
                                      stream) == -2,
          "cofb non-finite t");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 0.5f, 0.1f, 1,
                                      stream) == -2,
          "cofb chroma_n below range");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 13.0f, 0.1f, 1,
                                      stream) == -2,
          "cofb chroma_n above range");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 4.0f, 9e-5f, 1,
                                      stream) == -2,
          "cofb sigma below range");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 4.0f, 0.6f, 1,
                                      stream) == -2,
          "cofb sigma above range");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, Wz, Hz, 0.5f, 4.0f, 0.1f, 1,
                                      stream) == -2,
          "cofb bad dims");


    /* --- NaN/Inf pixel injection: rc stays valid and outputs remain finite --- */
    {
        std::vector<float> hBad = img;
        const float kNAN = std::numeric_limits<float>::quiet_NaN();
        const float kINF = std::numeric_limits<float>::infinity();
        if (!(u <= 40)) {
            hBad[3 * 5 + 0] = kNAN; hBad[3 * 5 + 1] = kINF; hBad[3 * 5 + 2] = -kINF;
            hBad[3 * 9 + 1] = kNAN; hBad[3 * 17 + 2] = kINF;
            hBad[3 * (u - 1) + 0] = kNAN;
        }
        upload_f32(dA, hBad); upload_f32(dB, hBad);
        std::vector<float> hProtBad(u);
        for (size_t i = 0; i < u; ++i) {
            hProtBad[i] = (i % 7 == 0) ? kNAN : ((i % 5 == 0) ? kINF : hProt[i]);
        }
        upload_f32(dP, hProtBad);
        const int rc_nan_pg = fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &cfg, stream);
        CHECK(rc_nan_pg == 0, "pg nan-inject rc");
        cudaStreamSynchronize(stream);
        std::vector<float> hO_nan; download_f32(hO_nan, dO, u * 3);
        CHECK(scan_all_finite(hO_nan.data(), u * 3), "pg nan-inject outputs finite");
        std::vector<float> hTNaN(u, kNAN);
        upload_f32(dT, hTNaN);
        const int rc_nan_cf = fdit_cofb_oklch_mix_rgb_f32(dA, dB, dT, dO, W, H, 0.5f, 4.0f, 0.1f, 1, stream);
        CHECK(rc_nan_cf == 0, "cofb nan-tmap rc");
        cudaStreamSynchronize(stream);
        std::vector<float> hO_nan2; download_f32(hO_nan2, dO, u * 3);
        CHECK(scan_all_finite(hO_nan2.data(), u * 3), "cofb nan-tmap outputs finite");
    }

    cudaFree(dO); cudaFree(dA); cudaFree(dB); cudaFree(dP); cudaFree(dT); cudaFree(dWs);
}

/* ================================================================== */
/* d) CUDA Graph capture and replay bit-exactness plus 0 B VRAM leak   */
/* ================================================================== */

static void test_vram_and_graph(cudaStream_t stream) {
    const int W = 32, H = 16;
    const size_t u = (size_t)W * H;
    const size_t rgb_b = u * 3 * sizeof(float);
    std::vector<float> Aimg = lcg_texture(W, H, 0x99u), Bimg = lcg_texture(W, H, 0x77u);

    float* dA = dev_alloc_bytes(rgb_b);
    float* dB = dev_alloc_bytes(rgb_b);
    float* dO = dev_alloc_bytes(rgb_b);
    float* dRef = dev_alloc_bytes(rgb_b);
    const int64_t ws_need = fdit_pore_graft_workspace_bytes(W, H, 1);
    void* dWs = nullptr;
    cudaMalloc(&dWs, (size_t)ws_need);
    CHECK(dA && dB && dO && dRef && dWs, "graph alloc");
    if (!dA || !dB || !dO || !dRef || !dWs) return;
    upload_f32(dA, Aimg); upload_f32(dB, Bimg);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);

    /* Direct reference result. */
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &cfg, stream) == 0, "graph ref rc");
    cudaStreamSynchronize(stream);

    /* Keep the direct-launch reference result in a properly sized host vector. */
    std::vector<float> hRef;
    download_f32(hRef, dO, u * 3);

    /* Poison the device output buffer before CUDA Graph capture and replay. */
    cudaMemset(dO, 0xFF, rgb_b);

    cudaStream_t cap = nullptr;
    cudaStreamCreate(&cap);
    cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal);
    const int rcC = fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &cfg, cap);
    CHECK(rcC == 0, "call inside capture returns 0");
    cudaGraph_t g = nullptr;
    cudaStreamEndCapture(cap, &g);
    CHECK(g != nullptr, "graph captured");
    cudaGraphExec_t ge = nullptr;
    if (g) cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    CHECK(ge != nullptr, "graph instantiated");
    if (ge) {
        for (int r = 0; r < 3; ++r) {           /* repeated replays stay stable */
            cudaGraphLaunch(ge, stream);
            cudaStreamSynchronize(stream);
        }
    }
    std::vector<float> hO;
    download_f32(hO, dO, u * 3);
    CHECK(std::memcmp(hO.data(), hRef.data(), rgb_b) == 0,
          "graph replay matches direct launch bitwise");
    CHECK(scan_all_finite(hO.data(), u * 3), "graph replay outputs finite after poison");
    if (ge) cudaGraphExecDestroy(ge);
    if (g) cudaGraphDestroy(g);
    cudaStreamDestroy(cap);

    /* Warm up once, then assert 0 B VRAM delta across 3 repeated cycles. */
    auto cycle = [&]() {
        fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &cfg, stream);
        fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 4.0f, 0.1f, 1, stream);
        cudaStreamSynchronize(stream);
    };
    cycle();                                     /* warm-up cycle */
    for (int c = 0; c < 3; ++c) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        cycle();
        size_t free_a = 0, total_a = 0;
        cudaMemGetInfo(&free_a, &total_a);
        CHECK(free_a == free_b, "0 B VRAM leak across warm cycle");
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dRef); cudaFree(dWs);
}

/* ------------------------------------------------------------------ */
/* e) 26 MP (6240 x 4160) warm benchmarks                              */
/* ------------------------------------------------------------------ */

static void test_bench_26mp(cudaStream_t stream) {
    const int W = 6240, H = 4160;
    const size_t npx = (size_t)W * H;                 /* 25958400 px */
    const size_t rgb_elems = npx * 3;
    const size_t rgb_bytes = rgb_elems * sizeof(float);       /* about 311.5 MB */

    float *dA = nullptr, *dB = nullptr, *dO = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dA), rgb_bytes) == cudaSuccess, "bench alloc A");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dB), rgb_bytes) == cudaSuccess, "bench alloc B");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dO), rgb_bytes) == cudaSuccess, "bench alloc O");
    if (!dA || !dB || !dO) return;

    std::vector<float> host(rgb_elems);
    uint32_t s = 0xC0FFEEu;
    for (size_t i = 0; i < rgb_elems; ++i) {
        s = s * 1664525u + 1013904223u;
        host[i] = (float)((s >> 8) & 0xFFFFFFu) / 16777215.0f;
    }
    cudaMemcpy(dA, host.data(), rgb_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, host.data(), rgb_bytes, cudaMemcpyHostToDevice);

    const int64_t ws_need = fdit_pore_graft_workspace_bytes(W, H, 1);
    void* dWs = nullptr;
    CHECK(ws_need > 0 && cudaMalloc(&dWs, (size_t)ws_need) == cudaSuccess, "bench alloc ws");
    if (!dWs) { cudaFree(dA); cudaFree(dB); cudaFree(dO); return; }

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);

    /* Warm up both kernels once before timing. */
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 4.0f, 0.1f, 1, stream) == 0, "bench cofb warm rc");
    CHECK(fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &cfg, stream) == 0, "bench pg warm rc");
    cudaStreamSynchronize(stream);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    const int reps = 5;
    cudaEventRecord(t0, stream);
    for (int r = 0; r < reps; ++r) {
        fdit_cofb_oklch_mix_rgb_f32(dA, dB, nullptr, dO, W, H, 0.5f, 4.0f, 0.1f, 1, stream);
    }
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms_cf = 0.0f; cudaEventElapsedTime(&ms_cf, t0, t1);
    std::printf("bench cofb_oklch_mix 26MP %.3f ms per rep\n", ms_cf / reps);
    CHECK(ms_cf / reps < 5.0f, "cofb_oklch_mix under 5 ms at 26MP");

    cudaEventRecord(t0, stream);
    for (int r = 0; r < reps; ++r) {
        fdit_pore_graft_rgb_f32(dA, dB, nullptr, dO, dWs, ws_need, W, H, &cfg, stream);
    }
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms_pg = 0.0f; cudaEventElapsedTime(&ms_pg, t0, t1);
    std::printf("bench pore_graft 26MP %.3f ms per rep\n", ms_pg / reps);
    CHECK(ms_pg / reps < 45.0f, "pore_graft under 45 ms at 26MP");

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dWs);
}


int main() {
    std::printf("== Pore Graft plus COFb (fdit-w15a) test suite ==\n");
    test_default_config_and_workspace();

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess) dev_count = 0;
    if (dev_count > 0) {
        cudaStream_t stream = nullptr;
        CHECK(cudaStreamCreate(&stream) == cudaSuccess, "test stream create");
        test_pore_parity(stream);
        test_cofb_invariants(stream);
        test_fail_closed(stream);
        test_vram_and_graph(stream);
        test_bench_26mp(stream);
        if (stream) cudaStreamDestroy(stream);
    } else {
        std::printf("SKIP GPU sections no CUDA device visible\n");
    }

    std::printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
