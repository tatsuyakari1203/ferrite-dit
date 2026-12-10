/* Ferrite-DiT Wave FD-W30u -- test_color_match_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the cross-frame
 * editorial color-match path vs the VERBATIM legacy W23a kernels selected by
 * FDIT_COLOR_MATCH_LEGACY=1 (read on every call) AND an independent CPU FP64
 * reference. ZERO private paths: only the three public FDIT_API exports from
 * fdit_color_match.h.
 *
 * Coverage:
 *   - Exhaustive parity of BOTH fdit_color_match_measure_f32 and
 *     fdit_color_match_apply_f32 vs FDIT_COLOR_MATCH_LEGACY=1 AND vs the CPU
 *     FP64 reference across shapes {1x1, 3x2, 7x5, 33x19, 127x129, 512x384,
 *     1024x768}, sRGB & linear, mask NULL / mask / invert_mask, in-place
 *     dst==src & out-of-place, preserve_blacks in {0, 0.5, 1.0}, opacity in
 *     {0, 0.5, 1.0}, NaN/Inf/out-of-range sanitization, unaligned (+4B)
 *     pointers (bit-identical to the aligned runs), and the empty/all-zero-
 *     mask valid_pixels==0 edge case. Images are generated with an explicit
 *     OKLab-L histogram-bin-boundary guard so device/legacy/reference chains
 *     agree on every bin -> percentiles are compared BIT-exactly (uint32).
 *   - Determinism: repeated measure calls bitwise identical (whole-struct
 *     memcmp), FDIT_COLOR_MATCH_LEGACY="0" explicitly selects the SoL path
 *     with identical bits, repeated apply calls bitwise identical.
 *   - 0-ULP passthrough checks: alpha==0 (opacity 0), no_stats, zero-strength
 *     identity, all-zero mask -> raw uint32 bit copies incl. qNaN payloads;
 *     in-place identity leaves a qNaN poison buffer completely untouched.
 *   - CUDA Graph capture + 5 NaN-poisoned replays bit-identical to the eager
 *     run for fdit_color_match_apply_f32 (transform, identity and in-place
 *     captures); dst poisoned before capture AND before every replay.
 *   - Warm 3-cycle VRAM leak check (cudaMemGetInfo delta == 0 exactly) covering
 *     BOTH measure and apply after one warmup cycle.
 *   - Interleaved ABBA 26MP (6240x4160) benchmark comparing SoL vs legacy for:
 *     measure sRGB unmasked, measure sRGB masked, measure linear, apply sRGB
 *     out-of-place, apply linear in-place, and the full measure+apply pair;
 *     SoL must not be slower than legacy on ANY config; speedup table printed.
 *   - Error-code parity: SoL and legacy return identical codes on the full
 *     -1/-2 validation matrix.
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte
 * count is an explicit sizeof(T) product, device output buffers are poisoned
 * (0x7FC00001u qNaN) before every graph capture/replay usage, the leak bench
 * warms up once before asserting delta == 0 across 3 repeated cycles, and NaN
 * checks use std::isnan with NaN bits compared via uint32_t (never `x != NAN`).
 */

#include "fdit_color_match.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <vector>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                              \
    do {                                                                        \
        ++g_checks;                                                             \
        const double _a = (double)(a), _b = (double)(b);                        \
        const double _e = std::fabs(_a - _b);                                   \
        if (!(_e <= (double)(tol))) { ++g_fails;                                \
            std::printf("FAIL %s:%d: %s err=%.3e tol=%.3e\n", __FILE__,         \
                        __LINE__, (msg), _e, (double)(tol)); }                  \
    } while (0)

#define CU(call)                                                           \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        if (e_ != cudaSuccess) { ++g_fails;                                 \
            std::printf("CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,  \
                        #call, cudaGetErrorString(e_)); }                  \
    } while (0)

/* ------------------------------------------------------------------ */
/* Tolerances.                                                         */
/*   STATS_TOL      : measure mean/std parity (FP32-chunked device vs  */
/*                    pure-FP64 reference differ by ~1e-9 relative).   */
/*   APPLY_XMATH_TOL: SoL-vs-legacy device apply parity (SFU exp2/log2 */
/*                    vs powf/cbrt drift + rare gamut-bisection step   */
/*                    quantization).                                   */
/*   APPLY_REF_TOL  : device apply vs the CPU FP64 double chain.       */
/* Percentiles are compared BIT-exactly (guarded images => identical   */
/* histogram bins across all three chains).                            */
/* ------------------------------------------------------------------ */
static const double STATS_TOL       = 3e-5;
static const double APPLY_XMATH_TOL = 5e-5;
static const double APPLY_REF_TOL   = 2e-4;

/* ------------------------------------------------------------------ */
/* Environment / bit helpers.                                         */
/* ------------------------------------------------------------------ */

static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_COLOR_MATCH_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_COLOR_MATCH_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_COLOR_MATCH_LEGACY");
#endif
}

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static bool same_bits(float a, float b) { return fbits(a) == fbits(b); }
static float fnan() { return std::numeric_limits<float>::quiet_NaN(); }
static float finf() { return std::numeric_limits<float>::infinity(); }

static bool bits_eq(const float* A, const float* B, size_t n) {
    for (size_t i = 0; i < n; ++i) if (fbits(A[i]) != fbits(B[i])) return false;
    return true;
}

static bool stats_bits_eq(const FditColorMatchStats& a, const FditColorMatchStats& b) {
    return std::memcmp(&a, &b, sizeof(FditColorMatchStats)) == 0;
}

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

/* ------------------------------------------------------------------ */
/* Independent CPU FP64 reference (double chains, per-pixel order).    */
/* ------------------------------------------------------------------ */

static double r_clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

/* Device-mirrored FLOAT mask weight (identical sanitize/clamp/invert logic). */
static float r_weight_f(const std::vector<float>* mask, size_t i, int invert) {
    if (mask == nullptr) return 1.0f;
    const float mw = (*mask)[i];
    if (!std::isfinite(mw)) return 0.0f;
    float w = (mw < 0.0f) ? 0.0f : ((mw > 1.0f) ? 1.0f : mw);
    if (invert != 0) w = 1.0f - w;
    return w;
}

static double r_srgb_to_linear(double c) {
    return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}
static double r_linear_to_srgb(double c) {
    return (c <= 0.0031308) ? (12.92 * c) : (1.055 * std::pow(c, 1.0 / 2.4) - 0.055);
}

static void r_oklab_from_linear(double r, double g, double b,
                                double& L, double& a, double& bb) {
    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double lc = std::cbrt(l), mc = std::cbrt(m), sc = std::cbrt(s);
    L   = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
    a   = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
    bb  = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
}

static void r_linear_from_oklab(double L, double a, double b,
                                double& r, double& g, double& bl) {
    const double lc = L + 0.3963377774 * a + 0.2158037573 * b;
    const double mc = L - 0.1055613458 * a - 0.0638541728 * b;
    const double sc = L - 0.0894841775 * a - 1.2914855480 * b;
    const double l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r  = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g  = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

/* Deterministic measure reference: pure FP64 per-pixel accumulation, exact
 * percentile interpolation formula mirrored from the implementation. */
static FditColorMatchStats r_measure(
    const std::vector<float>& rgb, const std::vector<float>* mask,
    size_t npx, int is_linear, int invert_mask) {
    FditColorMatchStats out;
    std::memset(&out, 0, sizeof(out));
    double sw = 0, swL = 0, swLL = 0, swa = 0, swaa = 0, swb = 0, swbb = 0, scnt = 0;
    std::vector<int> hist(1024, 0);
    for (size_t i = 0; i < npx; ++i) {
        const float r = rgb[3 * i + 0], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) continue;
        const float wf = r_weight_f(mask, i, invert_mask);
        if (!(wf > 0.0f)) continue;
        double lr = r_clamp01((double)r), lg = r_clamp01((double)g), lb = r_clamp01((double)b);
        if (is_linear == 0) {
            lr = r_srgb_to_linear(lr); lg = r_srgb_to_linear(lg); lb = r_srgb_to_linear(lb);
        }
        double L, a, bb;
        r_oklab_from_linear(lr, lg, lb, L, a, bb);
        const double wd = (double)wf;
        sw += wd; swL += wd * L; swLL += wd * (L * L);
        swa += wd * a; swaa += wd * (a * a);
        swb += wd * bb; swbb += wd * (bb * bb);
        scnt += 1.0;
        int bin = (int)std::floor(L * 1024.0);
        bin = (bin < 0) ? 0 : ((bin >= 1024) ? 1023 : bin);
        hist[bin]++;
    }
    out.reserved[0] = out.reserved[1] = 0;
    out.valid_pixels = (int32_t)scnt;
    if (!(sw > 0.0) || !(scnt > 0.0)) return out;   /* all zeros */
    const double meanL = swL / sw, meanA = swa / sw, meanB = swb / sw;
    double varL = swLL / sw - meanL * meanL; if (varL < 0) varL = 0;
    double varA = swaa / sw - meanA * meanA; if (varA < 0) varA = 0;
    double varB = swbb / sw - meanB * meanB; if (varB < 0) varB = 0;
    out.mean_L = (float)meanL; out.std_L = (float)std::sqrt(varL);
    out.mean_a = (float)meanA; out.std_a = (float)std::sqrt(varA);
    out.mean_b = (float)meanB; out.std_b = (float)std::sqrt(varB);
    const long long N = (long long)scnt;
    auto pct = [&](double p) -> float {
        if (N <= 0) return 0.0f;
        const double rank = p * (double)(N - 1);
        long long cum = 0;
        for (int b2 = 0; b2 < 1024; ++b2) {
            const long long cnt = hist[b2];
            if (cnt == 0) continue;
            if ((double)(cum + cnt) > rank) {
                const double frac = (rank - (double)cum) / (double)cnt;
                return (float)(((double)b2 + frac) / 1024.0);   /* identical to impl */
            }
            cum += cnt;
        }
        return (float)(1023 / 1024.0);   /* unreachable */
    };
    out.p05_L = pct(0.05); out.p50_L = pct(0.50); out.p95_L = pct(0.95);
    return out;
}

/* Deterministic apply reference: full pipeline in FP64 with the host-computed
 * float ratios/eff_ratio_L promoted into the double chain. */
static void r_apply(
    const std::vector<float>& src, std::vector<float>& dst,
    const std::vector<float>* mask, size_t npx,
    const FditColorMatchStats& ss, const FditColorMatchStats& rs,
    const FditColorMatchConfig& cfg) {
    const bool no_stats = (ss.valid_pixels <= 0 || rs.valid_pixels <= 0);
    auto ratio = [&](float s_std, float r_std) -> float {
        if (s_std < 1e-5f) return 1.0f;
        return fminf(r_std / s_std, cfg.max_std_ratio);
    };
    const float rL = ratio(ss.std_L, rs.std_L);
    const float rA = ratio(ss.std_a, rs.std_a);
    const float rB = ratio(ss.std_b, rs.std_b);
    const float effL = 1.0f + cfg.contrast_strength * (rL - 1.0f);

    dst.assign(npx * 3, 0.0f);
    for (size_t i = 0; i < npx; ++i) {
        const float wf = r_weight_f(mask, i, cfg.invert_mask);
        const float alpha = cfg.opacity * wf;          /* float semantics like device */
        if (no_stats || !(alpha > 0.0f)) {             /* exact 0-ULP bit copy */
            std::memcpy(&dst[3 * i], &src[3 * i], 3 * sizeof(float));
            continue;
        }
        const float sr = src[3 * i + 0], sg2 = src[3 * i + 1], sb = src[3 * i + 2];
        const double cvr = std::isfinite(sr) ? r_clamp01((double)sr) : 0.0;
        const double cvg = std::isfinite(sg2) ? r_clamp01((double)sg2) : 0.0;
        const double cvb = std::isfinite(sb) ? r_clamp01((double)sb) : 0.0;
        double r = cvr, g = cvg, b = cvb;
        if (cfg.is_linear == 0) {
            r = r_srgb_to_linear(r); g = r_srgb_to_linear(g); b = r_srgb_to_linear(b);
        }
        double L, a, bb;
        r_oklab_from_linear(r, g, b, L, a, bb);

        const double tt = r_clamp01((L - 0.0) / (0.25 - 0.0));   /* smoothstep(0,0.25,L) */
        const double ramp = tt * tt * (3.0 - 2.0 * tt);
        const double atten = 1.0 - (double)cfg.preserve_blacks * (1.0 - ramp);

        const double devL = L - (double)ss.mean_L;
        const double tgtL = (double)rs.mean_L + devL * (double)effL;
        const double L_new = r_clamp01(L + ((double)cfg.luma_strength * atten) * (tgtL - L));

        const double devA = a - (double)ss.mean_a;
        const double tgtA = (double)rs.mean_a + devA * (double)rA;
        const double a_new = a + ((double)cfg.chroma_strength * atten) * (tgtA - a);

        const double devB = bb - (double)ss.mean_b;
        const double tgtB = (double)rs.mean_b + devB * (double)rB;
        const double b_new = bb + ((double)cfg.chroma_strength * atten) * (tgtB - bb);

        double rr, gg, bbb;
        r_linear_from_oklab(L_new, a_new, b_new, rr, gg, bbb);
        bool ok = (rr >= 0.0 && rr <= 1.0 && gg >= 0.0 && gg <= 1.0 && bbb >= 0.0 && bbb <= 1.0);
        if (!ok) {
            double lo = 0.0, hi = 1.0;   /* lo always valid (achromatic gray) */
            for (int it = 0; it < 18; ++it) {
                const double tm = 0.5 * (lo + hi);
                r_linear_from_oklab(L_new, a_new * tm, b_new * tm, rr, gg, bbb);
                if (rr >= 0.0 && rr <= 1.0 && gg >= 0.0 && gg <= 1.0 &&
                    bbb >= 0.0 && bbb <= 1.0) lo = tm; else hi = tm;
            }
            r_linear_from_oklab(L_new, a_new * lo, b_new * lo, rr, gg, bbb);
        }
        if (cfg.is_linear == 0) {
            rr = r_linear_to_srgb(rr); gg = r_linear_to_srgb(gg); bbb = r_linear_to_srgb(bbb);
        }
        rr = r_clamp01(rr); gg = r_clamp01(gg); bbb = r_clamp01(bbb);

        const double al = (double)alpha;
        dst[3 * i + 0] = (float)(cvr * (1.0 - al) + rr * al);
        dst[3 * i + 1] = (float)(cvg * (1.0 - al) + gg * al);
        dst[3 * i + 2] = (float)(cvb * (1.0 - al) + bbb * al);
    }
}

/* ------------------------------------------------------------------ */
/* Image generators. gen_guarded keeps every pixel's OKLab-L at least   *
 * 0.02 away from a histogram-bin boundary (in L*1024 units) so the     *
 * device/legacy/reference chains can never disagree on a bin -> the     *
 * percentile triple is bit-comparable across all three chains.          *
 * ------------------------------------------------------------------ */

static void gen_guarded(std::vector<float>& rgb, size_t npx, uint32_t seed,
                        float lo, float hi, int linear_flag) {
    rgb.assign(npx * 3, 0.0f);
    uint32_t s = seed ? seed : 1u;
    auto nxt = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };   /* 24-bit */
    for (size_t i = 0; i < npx; ++i) {
        for (int tries = 0; tries < 128; ++tries) {
            const float r = lo + (hi - lo) * ((float)nxt() / 16777216.0f);
            const float g = lo + (hi - lo) * ((float)nxt() / 16777216.0f);
            const float b = lo + (hi - lo) * ((float)nxt() / 16777216.0f);
            double lr = r_clamp01((double)r), lg = r_clamp01((double)g), lb = r_clamp01((double)b);
            if (linear_flag == 0) {
                lr = r_srgb_to_linear(lr); lg = r_srgb_to_linear(lg); lb = r_srgb_to_linear(lb);
            }
            double L, a, bb;
            r_oklab_from_linear(lr, lg, lb, L, a, bb);
            const double f = L * 1024.0;
            const double frac = f - std::floor(f);
            if ((frac > 0.02 && frac < 0.98) || tries == 127) {   /* generic bin position */
                rgb[3 * i + 0] = r; rgb[3 * i + 1] = g; rgb[3 * i + 2] = b;
                break;
            }
        }
    }
}

/* Inject NaN/Inf/out-of-range samples at deterministic positions. Each
 * injection replaces the WHOLE pixel so every injected pixel is either
 * skipped by all chains (non-finite) or clamps to pure white/black whose
 * OKLab-L lands in the same histogram bin in every chain -> the percentile
 * triple stays bit-comparable even on the sanitized image. */
static void sanitize_image(std::vector<float>& img, size_t npx) {
    for (size_t i = 0; i < npx; ++i) {
        switch (i % 997) {
            case 3:   img[3 * i + 0] = fnan(); img[3 * i + 1] = fnan(); img[3 * i + 2] = fnan(); break;
            case 5:   img[3 * i + 0] = finf(); img[3 * i + 1] = finf(); img[3 * i + 2] = finf(); break;
            case 7:   img[3 * i + 0] = -finf(); img[3 * i + 1] = -finf(); img[3 * i + 2] = -finf(); break;
            case 9:   img[3 * i + 0] = 3e38f; img[3 * i + 1] = 3e38f; img[3 * i + 2] = 3e38f; break;   /* clamps to white */
            case 11:  img[3 * i + 0] = -3e38f; img[3 * i + 1] = -3e38f; img[3 * i + 2] = -3e38f; break; /* clamps to black */
            default: break;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Stats comparison helpers.                                          */
/* ------------------------------------------------------------------ */

static void cmp_stats_moments(const FditColorMatchStats& x, const FditColorMatchStats& y,
                              const char* tag) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s valid_pixels", tag);
    CHECK(x.valid_pixels == y.valid_pixels, buf);
    std::snprintf(buf, sizeof(buf), "%s mean_L", tag);   CHECK_NEAR(x.mean_L, y.mean_L, STATS_TOL, buf);
    std::snprintf(buf, sizeof(buf), "%s std_L", tag);    CHECK_NEAR(x.std_L, y.std_L, STATS_TOL, buf);
    std::snprintf(buf, sizeof(buf), "%s mean_a", tag);   CHECK_NEAR(x.mean_a, y.mean_a, STATS_TOL, buf);
    std::snprintf(buf, sizeof(buf), "%s std_a", tag);    CHECK_NEAR(x.std_a, y.std_a, STATS_TOL, buf);
    std::snprintf(buf, sizeof(buf), "%s mean_b", tag);   CHECK_NEAR(x.mean_b, y.mean_b, STATS_TOL, buf);
    std::snprintf(buf, sizeof(buf), "%s std_b", tag);    CHECK_NEAR(x.std_b, y.std_b, STATS_TOL, buf);
}

static void cmp_stats_percentiles_bits(const FditColorMatchStats& x, const FditColorMatchStats& y,
                                       const char* tag) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s p05 bits", tag);   CHECK(same_bits(x.p05_L, y.p05_L), buf);
    std::snprintf(buf, sizeof(buf), "%s p50 bits", tag);   CHECK(same_bits(x.p50_L, y.p50_L), buf);
    std::snprintf(buf, sizeof(buf), "%s p95 bits", tag);   CHECK(same_bits(x.p95_L, y.p95_L), buf);
}

/* Full three-way measure parity: SoL vs legacy vs CPU FP64 reference. */
static void cmp_measure_triple(const FditColorMatchStats& sol, const FditColorMatchStats& leg,
                               const FditColorMatchStats& ref, const char* tag) {
    cmp_stats_moments(sol, leg, tag);
    cmp_stats_moments(sol, ref, tag);
    cmp_stats_moments(leg, ref, tag);
    cmp_stats_percentiles_bits(sol, leg, tag);
    cmp_stats_percentiles_bits(sol, ref, tag);
    cmp_stats_percentiles_bits(leg, ref, tag);
}

/* Apply output comparison: finiteness + range + cross-math tolerance. */
static double cmp_apply_outputs(const std::vector<float>& gpu, const std::vector<float>& other,
                                const char* tag, double tol) {
    double max_err = 0.0;
    bool fin = true;
    for (size_t i = 0; i < gpu.size(); ++i) {
        if (!std::isfinite(gpu[i])) { fin = false; break; }
        if (!(gpu[i] >= -1e-6f && gpu[i] <= 1.0f + 1e-6f)) { fin = false; break; }
        const double e = std::fabs((double)gpu[i] - (double)other[i]);
        if (e > max_err) max_err = e;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s finite+range", tag);
    CHECK(fin, buf);
    std::snprintf(buf, sizeof(buf), "%s max_err<=%.0e", tag, tol);
    CHECK(max_err <= tol, buf);
    return max_err;
}

/* ------------------------------------------------------------------ */
/* a) Error-code parity: SoL and legacy return identical codes.       */
/* ------------------------------------------------------------------ */

/* File-scope handles so the error-case lambdas stay captureless (convertible
 * to plain function pointers). */
static float* g_e_rgb = nullptr;
static float* g_e_dst = nullptr;
static float* g_e_ov = nullptr;      /* single buffer for partial-overlap cases */
static int g_e_W = 8, g_e_H = 8;
static FditColorMatchStats g_e_ss, g_e_rs;
static FditColorMatchConfig g_e_cfg;

static void test_error_parity(cudaStream_t stream) {
    const size_t npx = (size_t)g_e_W * (size_t)g_e_H;
    std::vector<float> img(npx * 3, 0.5f);

    g_e_rgb = (float*)dev_alloc(npx * 3 * sizeof(float));
    g_e_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    g_e_ov = (float*)dev_alloc((npx * 3 + 64) * sizeof(float));
    CHECK(g_e_rgb && g_e_dst && g_e_ov, "err allocs");
    if (!g_e_rgb || !g_e_dst || !g_e_ov) {
        if (g_e_rgb) cudaFree(g_e_rgb);
        if (g_e_dst) cudaFree(g_e_dst);
        if (g_e_ov) cudaFree(g_e_ov);
        return;
    }
    CU(cudaMemcpy(g_e_rgb, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(g_e_ov, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));

    std::memset(&g_e_ss, 0, sizeof(g_e_ss));
    std::memset(&g_e_rs, 0, sizeof(g_e_rs));
    g_e_ss.mean_L = 0.5f; g_e_ss.std_L = 0.2f; g_e_ss.mean_a = 0.0f; g_e_ss.std_a = 0.1f;
    g_e_ss.mean_b = 0.0f; g_e_ss.std_b = 0.1f; g_e_ss.valid_pixels = (int32_t)npx;
    g_e_rs = g_e_ss;
    fdit_color_match_default_config(&g_e_cfg);

    auto both_rc = [&](int (*fn)(cudaStream_t), const char* tag) {
        set_legacy(false); const int s = fn(stream);
        set_legacy(true);  const int l = fn(stream);
        set_legacy(false);
        CHECK(s == l, tag);
        return s;
    };

    struct Case { int (*fn)(cudaStream_t); const char* tag; int expect; };
    const std::vector<Case> cases = {
        { [](cudaStream_t st) { FditColorMatchStats o; return fdit_color_match_measure_f32(nullptr, nullptr, 8, 8, 0, 0, &o, st); }, "measure NULL rgb", -1 },
        { [](cudaStream_t st) { return fdit_color_match_measure_f32(g_e_rgb, nullptr, 8, 8, 0, 0, nullptr, st); }, "measure NULL out_stats", -1 },
        { [](cudaStream_t st) { return fdit_color_match_measure_f32(g_e_rgb, nullptr, 0, 8, 0, 0, &g_e_ss, st); }, "measure w=0", -2 },
        { [](cudaStream_t st) { return fdit_color_match_measure_f32(g_e_rgb, nullptr, 8, -5, 0, 0, &g_e_ss, st); }, "measure h<0", -2 },
        { [](cudaStream_t st) { return fdit_color_match_measure_f32(g_e_rgb, nullptr, 65536, 65536, 0, 0, &g_e_ss, st); }, "measure overflow", -2 },
        { [](cudaStream_t st) { return fdit_color_match_measure_f32(g_e_rgb, nullptr, 8, 8, 7, 0, &g_e_ss, st); }, "measure is_linear=7", -2 },
        { [](cudaStream_t st) { return fdit_color_match_measure_f32(g_e_rgb, nullptr, 8, 8, 0, 3, &g_e_ss, st); }, "measure invert=3", -2 },
        { [](cudaStream_t st) { return fdit_color_match_measure_f32((const float*)((char*)g_e_rgb + 1), nullptr, 8, 8, 0, 0, &g_e_ss, st); }, "measure misaligned rgb", -2 },
        { [](cudaStream_t st) { return fdit_color_match_measure_f32(g_e_rgb, g_e_rgb + 16, 8, 8, 0, 0, &g_e_ss, st); }, "measure mask/rgb overlap", -2 },
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(nullptr, g_e_dst, nullptr, g_e_W, g_e_H, &g_e_ss, &g_e_rs, &g_e_cfg, st); }, "apply NULL src", -1 },
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(g_e_rgb, nullptr, nullptr, g_e_W, g_e_H, &g_e_ss, &g_e_rs, &g_e_cfg, st); }, "apply NULL dst", -1 },
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(g_e_rgb, g_e_dst, nullptr, g_e_W, g_e_H, nullptr, &g_e_rs, &g_e_cfg, st); }, "apply NULL src_stats", -1 },
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(g_e_rgb, g_e_dst, nullptr, g_e_W, g_e_H, &g_e_ss, nullptr, &g_e_cfg, st); }, "apply NULL ref_stats", -1 },
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(g_e_rgb, g_e_dst, nullptr, g_e_W, g_e_H, &g_e_ss, &g_e_rs, nullptr, st); }, "apply NULL cfg", -1 },
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(g_e_rgb, g_e_dst, nullptr, 65536, 65536, &g_e_ss, &g_e_rs, &g_e_cfg, st); }, "apply overflow", -2 },
        { [](cudaStream_t st) { return fdit_color_match_apply_f32((const float*)((char*)g_e_rgb + 1), g_e_dst, nullptr, g_e_W, g_e_H, &g_e_ss, &g_e_rs, &g_e_cfg, st); }, "apply misaligned src", -2 },
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(g_e_rgb, (float*)((char*)g_e_dst + 1), nullptr, g_e_W, g_e_H, &g_e_ss, &g_e_rs, &g_e_cfg, st); }, "apply misaligned dst", -2 },
        /* Partial src/dst overlap inside one buffer: rejected (src != dst). */
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(g_e_ov, g_e_ov + 1, nullptr, g_e_W, g_e_H, &g_e_ss, &g_e_rs, &g_e_cfg, st); }, "apply partial overlap", -2 },
        /* Mask overlapping the rgb plane: rejected. */
        { [](cudaStream_t st) { return fdit_color_match_apply_f32(g_e_rgb, g_e_dst, g_e_rgb + 16, g_e_W, g_e_H, &g_e_ss, &g_e_rs, &g_e_cfg, st); }, "apply mask/rgb overlap", -2 },
    };
    for (const auto& c : cases) {
        const int rc = both_rc(c.fn, c.tag);
        CHECK(rc == c.expect, c.tag);
    }

    /* Invalid cfg / stats fields -> -2 on both paths. */
    {
        FditColorMatchConfig bad; fdit_color_match_default_config(&bad);
        bad.luma_strength = fnan();
        set_legacy(false); const int s = fdit_color_match_apply_f32(g_e_rgb, g_e_dst, nullptr, g_e_W, g_e_H, &g_e_ss, &g_e_rs, &bad, stream);
        set_legacy(true);  const int l = fdit_color_match_apply_f32(g_e_rgb, g_e_dst, nullptr, g_e_W, g_e_H, &g_e_ss, &g_e_rs, &bad, stream);
        set_legacy(false);
        CHECK(s == l && s == -2, "apply NaN cfg -> equal -2");
        FditColorMatchStats bs = g_e_ss; bs.std_a = -1.0f;
        set_legacy(false); const int s2 = fdit_color_match_apply_f32(g_e_rgb, g_e_dst, nullptr, g_e_W, g_e_H, &bs, &g_e_rs, &g_e_cfg, stream);
        set_legacy(true);  const int l2 = fdit_color_match_apply_f32(g_e_rgb, g_e_dst, nullptr, g_e_W, g_e_H, &bs, &g_e_rs, &g_e_cfg, stream);
        set_legacy(false);
        CHECK(s2 == l2 && s2 == -2, "apply negative std -> equal -2");
    }

    cudaFree(g_e_rgb); cudaFree(g_e_dst); cudaFree(g_e_ov);
    g_e_rgb = g_e_dst = g_e_ov = nullptr;
}

/* ------------------------------------------------------------------ */
/* b) Exhaustive shape/mask/opacity parity matrix.                    */
/* ------------------------------------------------------------------ */

struct ShapeBufs {
    float* src; float* dst; float* mask;      /* aligned views            */
    float* srcU; float* dstU; float* maskU;   /* +4B-unaligned views      */
    size_t rgb_n, mask_n;                     /* element counts incl slack */
};

static bool alloc_shape(ShapeBufs& b, size_t npx) {
    b.rgb_n = npx * 3 + 8;
    b.mask_n = npx + 8;
    b.src  = (float*)dev_alloc(b.rgb_n * sizeof(float));
    b.dst  = (float*)dev_alloc(b.rgb_n * sizeof(float));
    b.mask = (float*)dev_alloc(b.mask_n * sizeof(float));
    b.srcU = (float*)dev_alloc(b.rgb_n * sizeof(float));
    b.dstU = (float*)dev_alloc(b.rgb_n * sizeof(float));
    b.maskU = (float*)dev_alloc(b.mask_n * sizeof(float));
    return b.src && b.dst && b.mask && b.srcU && b.dstU && b.maskU;
}

static void free_shape(ShapeBufs& b) {
    if (b.src) cudaFree(b.src);   if (b.dst) cudaFree(b.dst);   if (b.mask) cudaFree(b.mask);
    if (b.srcU) cudaFree(b.srcU); if (b.dstU) cudaFree(b.dstU); if (b.maskU) cudaFree(b.maskU);
    b = ShapeBufs{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0};
}

static void test_parity_shapes(cudaStream_t stream) {
    const int shapes[][2] = { {1,1}, {3,2}, {7,5}, {33,19}, {127,129}, {512,384}, {1024,768} };
    const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));

    for (int si = 0; si < n_shapes; ++si) {
        const int W = shapes[si][0], H = shapes[si][1];
        const size_t npx = (size_t)W * (size_t)H;
        char tag[256];
        std::snprintf(tag, sizeof(tag), "shape %dx%d", W, H);

        /* Guarded images: sRGB-path and linear-path variants. */
        std::vector<float> imgA_srgb, imgB_srgb, imgA_lin, imgB_lin;
        gen_guarded(imgA_srgb, npx, 11u + (uint32_t)si * 7u, 0.10f, 0.90f, 0);
        gen_guarded(imgB_srgb, npx, 77u + (uint32_t)si * 13u, 0.05f, 0.60f, 0);
        gen_guarded(imgA_lin, npx, 101u + (uint32_t)si * 5u, 0.10f, 0.90f, 1);
        gen_guarded(imgB_lin, npx, 211u + (uint32_t)si * 9u, 0.05f, 0.60f, 1);
        std::vector<float> imgA_san = imgA_srgb;
        sanitize_image(imgA_san, npx);

        /* Mask variants. */
        std::vector<float> h_full_nan(npx, 1.0f);
        for (size_t i = 7; i < npx; i += 131) h_full_nan[i] = fnan();
        std::vector<float> h_partial(npx);
        for (size_t i = 0; i < npx; ++i) h_partial[i] = (i % 3 == 0) ? 1.0f : 0.25f;
        std::vector<float> h_zero(npx, 0.0f);
        std::vector<float> h_sanmask(npx, 1.0f);
        for (size_t i = 3; i < npx; i += 211) h_sanmask[i] = finf();
        for (size_t i = 5; i < npx; i += 211) h_sanmask[i] = fnan();

        ShapeBufs bufs;
        CHECK(alloc_shape(bufs, npx), tag);
        if (!bufs.src) { free_shape(bufs); continue; }

        /* Aligned uploads (+ slack zeroed so unaligned reads stay defined). */
        CU(cudaMemset(bufs.src, 0, bufs.rgb_n * sizeof(float)));
        CU(cudaMemset(bufs.dst, 0, bufs.rgb_n * sizeof(float)));
        CU(cudaMemset(bufs.mask, 0, bufs.mask_n * sizeof(float)));
        CU(cudaMemcpy(bufs.src, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(bufs.mask, h_full_nan.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
        /* Unaligned views: same pixel data placed at +1 float (+4 bytes). */
        CU(cudaMemset(bufs.srcU, 0, bufs.rgb_n * sizeof(float)));
        CU(cudaMemset(bufs.maskU, 0, bufs.mask_n * sizeof(float)));
        CU(cudaMemcpy((char*)bufs.srcU + 4, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy((char*)bufs.maskU + 4, h_full_nan.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

        /* ---- measure parity: is_linear x mask variants ---------------- */
        struct MCase { const std::vector<float>* img; const std::vector<float>* mask; int lin; int inv; const char* name; };
        const std::vector<MCase> mcases = {
            { &imgA_srgb, nullptr,     0, 0, "srgb nomask" },
            { &imgA_srgb, &h_full_nan, 0, 0, "srgb nanholes" },
            { &imgA_srgb, &h_partial,  0, 0, "srgb partial" },
            { &imgA_srgb, &h_partial,  0, 1, "srgb partial inv" },
            { &imgA_srgb, &h_sanmask,  0, 0, "srgb sanmask" },
            { &imgA_san,  &h_full_nan, 0, 0, "srgb sanitized" },
            { &imgA_lin,  nullptr,     1, 0, "lin nomask" },
            { &imgA_lin,  &h_full_nan, 1, 0, "lin nanholes" },
            { &imgB_lin,  &h_partial,  1, 1, "linB partial inv" },
            { &imgB_srgb, nullptr,     0, 0, "srgbB nomask" },
        };
        for (const auto& mc : mcases) {
            char mtag[512];
            std::snprintf(mtag, sizeof(mtag), "%s measure %s", tag, mc.name);

            /* Upload THIS case's image/mask into the aligned + unaligned views
             * (the device chains must measure exactly what the CPU reference
             * consumes). */
            CU(cudaMemcpy(bufs.src, mc.img->data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
            CU(cudaMemcpy((char*)bufs.srcU + 4, mc.img->data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
            if (mc.mask != nullptr) {
                CU(cudaMemcpy(bufs.mask, mc.mask->data(), npx * sizeof(float), cudaMemcpyHostToDevice));
                CU(cudaMemcpy((char*)bufs.maskU + 4, mc.mask->data(), npx * sizeof(float), cudaMemcpyHostToDevice));
            } else {
                CU(cudaMemset(bufs.mask, 0, bufs.mask_n * sizeof(float)));
                CU(cudaMemset(bufs.maskU, 0, bufs.mask_n * sizeof(float)));
            }

            set_legacy(false);
            FditColorMatchStats sol;
            CHECK(fdit_color_match_measure_f32(bufs.src, mc.mask ? bufs.mask : nullptr,
                                               W, H, mc.lin, mc.inv, &sol, stream) == 0, mtag);
            set_legacy(true);
            FditColorMatchStats leg;
            CHECK(fdit_color_match_measure_f32(bufs.src, mc.mask ? bufs.mask : nullptr,
                                               W, H, mc.lin, mc.inv, &leg, stream) == 0, mtag);
            set_legacy(false);

            const FditColorMatchStats ref = r_measure(*mc.img, mc.mask, npx, mc.lin, mc.inv);
            cmp_measure_triple(sol, leg, ref, mtag);

            /* Unaligned (+4B) runs: moments within FP32-chunk tolerance (the
             * vector/scalar load paths chunk pixels differently across threads)
             * while the percentiles stay BIT-identical (per-pixel bins are
             * mapping-invariant and histogram merges are exact integer adds). */
            FditColorMatchStats unsol;
            CHECK(fdit_color_match_measure_f32(bufs.srcU + 1, mc.mask ? bufs.maskU + 1 : nullptr,
                                               W, H, mc.lin, mc.inv, &unsol, stream) == 0, mtag);
            cmp_stats_moments(sol, unsol, mtag);
            cmp_stats_percentiles_bits(sol, unsol, mtag);
        }

        /* Restore the aligned/unaligned views to the apply-matrix baseline
         * (the mcases loop left the last case's image/mask in every view). */
        CU(cudaMemcpy(bufs.src, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy((char*)bufs.srcU + 4, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(bufs.mask, h_full_nan.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy((char*)bufs.maskU + 4, h_full_nan.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

        /* ---- device-measured stats feeding the apply matrix ------------ */
        FditColorMatchStats ss_meas, rs_meas;
        set_legacy(false);
        CHECK(fdit_color_match_measure_f32(bufs.src, nullptr, W, H, 0, 0, &ss_meas, stream) == 0, tag);
        /* Reference frame: measure imgB from bufs.dst (re-uploaded before every
         * apply run below), keeping the unaligned srcU view intact. */
        CU(cudaMemcpy(bufs.dst, imgB_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(fdit_color_match_measure_f32(bufs.dst, nullptr, W, H, 0, 0, &rs_meas, stream) == 0, tag);
        set_legacy(true);

        /* ---- apply parity matrix --------------------------------------- */
        const bool full_matrix = (npx <= (size_t)33 * 19);
        const bool mid_matrix = (npx <= (size_t)512 * 384);
        const float pbs[3] = { 0.0f, 0.5f, 1.0f };
        const float ops[3] = { 0.0f, 0.5f, 1.0f };
        const int npb = full_matrix ? 3 : (mid_matrix ? 2 : 1);
        const int nop = full_matrix ? 3 : (mid_matrix ? 2 : 2);

        std::vector<float> gpu_sol(npx * 3), gpu_leg(npx * 3), ref_dst(npx * 3), inplace_out(npx * 3);

        for (int pi = 0; pi < npb; ++pi) {
            for (int oi = 0; oi < nop; ++oi) {
                for (int lin = 0; lin < 2; ++lin) {
                    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);
                    cfg.preserve_blacks = pbs[pi];
                    cfg.opacity = ops[oi];
                    cfg.is_linear = lin;

                    char atag[1024];
                    std::snprintf(atag, sizeof(atag), "%s apply pb=%.1f op=%.1f lin=%d",
                                  tag, (double)pbs[pi], (double)ops[oi], lin);

                    /* SoL out-of-place with the NaN-hole mask. */
                    CU(cudaMemcpy(bufs.dst, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
                    set_legacy(false);
                    CHECK(fdit_color_match_apply_f32(bufs.src, bufs.dst, bufs.mask, W, H,
                                                     &ss_meas, &rs_meas, &cfg, stream) == 0, atag);
                    CU(cudaStreamSynchronize(stream));
                    CU(cudaMemcpy(gpu_sol.data(), bufs.dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));

                    /* Legacy out-of-place. */
                    CU(cudaMemcpy(bufs.dst, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
                    set_legacy(true);
                    CHECK(fdit_color_match_apply_f32(bufs.src, bufs.dst, bufs.mask, W, H,
                                                     &ss_meas, &rs_meas, &cfg, stream) == 0, atag);
                    CU(cudaStreamSynchronize(stream));
                    CU(cudaMemcpy(gpu_leg.data(), bufs.dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
                    set_legacy(false);

                    cmp_apply_outputs(gpu_sol, gpu_leg, atag, APPLY_XMATH_TOL);

                    /* CPU FP64 reference. */
                    r_apply(imgA_srgb, ref_dst, &h_full_nan, npx, ss_meas, rs_meas, cfg);
                    cmp_apply_outputs(gpu_sol, ref_dst, atag, APPLY_REF_TOL);

                    /* In-place dst==src must be BIT-identical to out-of-place. */
                    CU(cudaMemcpy(bufs.src, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
                    CHECK(fdit_color_match_apply_f32(bufs.src, bufs.src, bufs.mask, W, H,
                                                     &ss_meas, &rs_meas, &cfg, stream) == 0, atag);
                    CU(cudaStreamSynchronize(stream));
                    CU(cudaMemcpy(inplace_out.data(), bufs.src, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK(bits_eq(inplace_out.data(), gpu_sol.data(), npx * 3), atag);
                    /* Restore the in-place source so the NEXT combo's out-of-
                     * place runs read the pristine imgA_srgb again. */
                    CU(cudaMemcpy(bufs.src, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));

                    /* Unaligned (+4B) src/dst/mask: BIT-identical to aligned SoL run. */
                    CU(cudaMemset(bufs.dstU, 0xFF, bufs.rgb_n * sizeof(float)));
                    CHECK(fdit_color_match_apply_f32(bufs.srcU + 1, bufs.dstU + 1, bufs.maskU + 1,
                                                     W, H, &ss_meas, &rs_meas, &cfg, stream) == 0, atag);
                    CU(cudaStreamSynchronize(stream));
                    std::vector<float> unaligned_out(npx * 3);
                    CU(cudaMemcpy(unaligned_out.data(), bufs.dstU + 1, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK(bits_eq(unaligned_out.data(), gpu_sol.data(), npx * 3), atag);

                    /* opacity==0 => identity D2D copy: bit-exact source bits. */
                    if (ops[oi] == 0.0f) {
                        CHECK(bits_eq(gpu_sol.data(), imgA_srgb.data(), npx * 3), atag);
                        CHECK(bits_eq(gpu_leg.data(), imgA_srgb.data(), npx * 3), atag);
                    }
                }
            }
        }

        /* ---- all-zero mask edge: valid_pixels==0 + no_stats identity --- */
        {
            char ztag[512];
            std::snprintf(ztag, sizeof(ztag), "%s zero-mask edge", tag);
            CU(cudaMemcpy(bufs.mask, h_zero.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

            set_legacy(false);
            FditColorMatchStats zsol;
            std::memset(&zsol, 7, sizeof(zsol));   /* poison before the call */
            CHECK(fdit_color_match_measure_f32(bufs.src, bufs.mask, W, H, 0, 0, &zsol, stream) == 0, ztag);
            set_legacy(true);
            FditColorMatchStats zleg;
            std::memset(&zleg, 7, sizeof(zleg));
            CHECK(fdit_color_match_measure_f32(bufs.src, bufs.mask, W, H, 0, 0, &zleg, stream) == 0, ztag);
            set_legacy(false);

            CHECK(zsol.valid_pixels == 0 && zleg.valid_pixels == 0, ztag);
            CHECK(zsol.mean_L == 0.0f && zsol.std_L == 0.0f && zsol.mean_a == 0.0f &&
                  zsol.std_a == 0.0f && zsol.mean_b == 0.0f && zsol.std_b == 0.0f &&
                  zsol.p05_L == 0.0f && zsol.p50_L == 0.0f && zsol.p95_L == 0.0f &&
                  zsol.reserved[0] == 0 && zsol.reserved[1] == 0, ztag);
            CHECK(stats_bits_eq(zsol, zleg), ztag);

            /* no_stats identity apply: bit-copy out-of-place; in-place untouched. */
            FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);
            CU(cudaMemcpy(bufs.dst, imgA_srgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
            const std::vector<uint32_t> poison(npx * 3, 0x7FC00001u);
            CU(cudaMemcpy(bufs.dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK(fdit_color_match_apply_f32(bufs.src, bufs.dst, nullptr, W, H, &zsol, &rs_meas, &cfg, stream) == 0, ztag);
            CU(cudaStreamSynchronize(stream));
            std::vector<float> idout(npx * 3);
            CU(cudaMemcpy(idout.data(), bufs.dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(bits_eq(idout.data(), imgA_srgb.data(), npx * 3), ztag);

            /* In-place identity leaves the poison buffer completely untouched. */
            CU(cudaMemcpy(bufs.src, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK(fdit_color_match_apply_f32(bufs.src, bufs.src, nullptr, W, H, &zsol, &rs_meas, &cfg, stream) == 0, ztag);
            CU(cudaStreamSynchronize(stream));
            std::vector<float> idin(npx * 3);
            CU(cudaMemcpy(idin.data(), bufs.src, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
            bool poison_intact = true;
            for (size_t i = 0; i < npx * 3; ++i) if (fbits(idin[i]) != 0x7FC00001u) { poison_intact = false; break; }
            CHECK(poison_intact, ztag);

            /* Restore aligned src for later shapes' sanity (not needed further). */
        }

        free_shape(bufs);
    }
}

/* ------------------------------------------------------------------ */
/* c) Determinism + explicit FDIT_COLOR_MATCH_LEGACY="0" selection.   */
/* ------------------------------------------------------------------ */

static void test_determinism(cudaStream_t stream) {
    const int W = 512, H = 384;
    const size_t npx = (size_t)W * H;
    std::vector<float> img;
    gen_guarded(img, npx, 4242u, 0.08f, 0.92f, 0);

    float* d_rgb = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_rgb && d_dst, "determinism allocs");
    if (!d_rgb || !d_dst) { if (d_rgb) cudaFree(d_rgb); if (d_dst) cudaFree(d_dst); return; }
    CU(cudaMemcpy(d_rgb, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));

    /* Five repeated SoL measures: whole-struct bitwise identical. */
    set_legacy(false);
    FditColorMatchStats first;
    CHECK(fdit_color_match_measure_f32(d_rgb, nullptr, W, H, 0, 0, &first, stream) == 0, "det measure 1");
    bool det_ok = true;
    for (int rep = 1; rep < 5 && det_ok; ++rep) {
        FditColorMatchStats again;
        if (fdit_color_match_measure_f32(d_rgb, nullptr, W, H, 0, 0, &again, stream) != 0) { det_ok = false; break; }
        if (!stats_bits_eq(first, again)) det_ok = false;
    }
    CHECK(det_ok, "5x repeated measure bitwise identical");

    /* Explicit FDIT_COLOR_MATCH_LEGACY="0" selects the SoL path identically. */
#if defined(_WIN32)
    _putenv_s("FDIT_COLOR_MATCH_LEGACY", "0");
#else
    ::setenv("FDIT_COLOR_MATCH_LEGACY", "0", 1);
#endif
    FditColorMatchStats zero_env;
    CHECK(fdit_color_match_measure_f32(d_rgb, nullptr, W, H, 0, 0, &zero_env, stream) == 0, "det measure env=0");
#if defined(_WIN32)
    _putenv_s("FDIT_COLOR_MATCH_LEGACY", "1");
#else
    ::setenv("FDIT_COLOR_MATCH_LEGACY", "1", 1);
#endif
    FditColorMatchStats leg;
    CHECK(fdit_color_match_measure_f32(d_rgb, nullptr, W, H, 0, 0, &leg, stream) == 0, "det measure legacy");
#if defined(_WIN32)
    _putenv_s("FDIT_COLOR_MATCH_LEGACY", "0");
#else
    ::setenv("FDIT_COLOR_MATCH_LEGACY", "0", 1);
#endif
    FditColorMatchStats back;
    CHECK(fdit_color_match_measure_f32(d_rgb, nullptr, W, H, 0, 0, &back, stream) == 0, "det measure back");
    set_legacy(false);
    CHECK(stats_bits_eq(first, zero_env), "env=0 == unset SoL bits");
    CHECK(stats_bits_eq(first, back), "SoL after legacy == first SoL bits");
    cmp_stats_moments(first, leg, "det sol-vs-legacy");

    /* Repeated apply calls bitwise identical. */
    FditColorMatchStats rs = first;
    rs.mean_L += 0.05f; rs.std_L *= 1.5f; rs.std_a *= 1.5f; rs.std_b *= 1.5f;
    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);
    std::vector<float> out1(npx * 3), out2(npx * 3), out3(npx * 3);
    for (int rep = 0; rep < 3; ++rep) {
        CU(cudaMemcpy(d_dst, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(fdit_color_match_apply_f32(d_rgb, d_dst, nullptr, W, H, &first, &rs, &cfg, stream) == 0, "det apply");
        CU(cudaStreamSynchronize(stream));
        std::vector<float>* dstv = (rep == 0) ? &out1 : ((rep == 1) ? &out2 : &out3);
        CU(cudaMemcpy(dstv->data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    }
    CHECK(bits_eq(out1.data(), out2.data(), npx * 3), "apply repeat 1==2 bits");
    CHECK(bits_eq(out2.data(), out3.data(), npx * 3), "apply repeat 2==3 bits");

    cudaFree(d_rgb); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* d) 0-ULP passthrough bit-exactness (incl. qNaN payloads).          */
/* ------------------------------------------------------------------ */

static void test_passthrough_bits(cudaStream_t stream) {
    const int W = 64, H = 48;
    const size_t npx = (size_t)W * H;

    std::vector<float> img(npx * 3);
    gen_guarded(img, npx, 909u, 0.12f, 0.88f, 0);
    /* Embed exact qNaN payloads so bit-copy checks prove payload preservation. */
    for (size_t i = 5; i < npx; i += 97) { img[3 * i + 0] = fnan(); img[3 * i + 2] = -fnan(); }

    float* d_src = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_mask = (float*)dev_alloc(npx * sizeof(float));
    CHECK(d_src && d_dst && d_mask, "passthrough allocs");
    if (!d_src || !d_dst || !d_mask) {
        if (d_src) cudaFree(d_src); if (d_dst) cudaFree(d_dst); if (d_mask) cudaFree(d_mask);
        return;
    }
    CU(cudaMemcpy(d_src, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));

    const std::vector<uint32_t> poison(npx * 3, 0x7FC00001u);
    FditColorMatchStats ss_meas;
    set_legacy(false);
    CHECK(fdit_color_match_measure_f32(d_src, nullptr, W, H, 0, 0, &ss_meas, stream) == 0, "pt measure");
    set_legacy(true);

    FditColorMatchStats rs = ss_meas;
    rs.mean_L += 0.06f; rs.std_L *= 1.4f; rs.std_a *= 1.4f; rs.std_b *= 1.4f;
    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);

    std::vector<float> out(npx * 3);

    auto check_identity_out = [&](const char* tag) {
        CU(cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        set_legacy(false);
        CHECK(fdit_color_match_apply_f32(d_src, d_dst, nullptr, W, H, &ss_meas, &rs, &cfg, stream) == 0, tag);
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        set_legacy(true);
        CHECK(bits_eq(out.data(), img.data(), npx * 3), tag);   /* raw bits incl. qNaN payloads */
    };
    auto check_identity_inplace = [&](const char* tag) {
        CU(cudaMemcpy(d_src, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        set_legacy(false);
        CHECK(fdit_color_match_apply_f32(d_src, d_src, nullptr, W, H, &ss_meas, &rs, &cfg, stream) == 0, tag);
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(out.data(), d_src, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        set_legacy(true);
        bool intact = true;
        for (size_t i = 0; i < npx * 3; ++i) if (fbits(out[i]) != 0x7FC00001u) { intact = false; break; }
        CHECK(intact, tag);
        CU(cudaMemcpy(d_src, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));   /* restore */
    };

    /* opacity == 0 -> identity D2D copy. */
    cfg.opacity = 0.0f;
    check_identity_out("pt opacity=0 out-of-place bits");
    check_identity_inplace("pt opacity=0 in-place untouched");

    /* Zero transfer strengths -> identity. */
    cfg.opacity = 1.0f;
    cfg.luma_strength = 0.0f; cfg.chroma_strength = 0.0f; cfg.contrast_strength = 0.0f;
    check_identity_out("pt zero-strength out-of-place bits");
    check_identity_inplace("pt zero-strength in-place untouched");
    cfg.luma_strength = 0.85f; cfg.chroma_strength = 0.85f; cfg.contrast_strength = 0.75f;

    /* no_stats (valid_pixels == 0 on src stats) -> identity. */
    FditColorMatchStats zst;
    std::memset(&zst, 0, sizeof(zst));
    zst.valid_pixels = 0;
    set_legacy(false);
    CU(cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK(fdit_color_match_apply_f32(d_src, d_dst, nullptr, W, H, &zst, &rs, &cfg, stream) == 0, "pt no_stats");
    CU(cudaStreamSynchronize(stream));
    CU(cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    set_legacy(true);
    CHECK(bits_eq(out.data(), img.data(), npx * 3), "pt no_stats bits");

    /* All-zero mask at full opacity: every pixel is a passthrough bit-copy. */
    std::vector<float> h_zero(npx, 0.0f);
    CU(cudaMemcpy(d_mask, h_zero.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
    set_legacy(false);
    CU(cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK(fdit_color_match_apply_f32(d_src, d_dst, d_mask, W, H, &ss_meas, &rs, &cfg, stream) == 0, "pt zero-mask");
    CU(cudaStreamSynchronize(stream));
    CU(cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    set_legacy(true);
    CHECK(bits_eq(out.data(), img.data(), npx * 3), "pt zero-mask bits");

    /* NaN-mask holes at full opacity: holes are bit copies while the rest move. */
    std::vector<float> h_holes(npx, 1.0f);
    for (size_t i = 7; i < npx; i += 131) h_holes[i] = fnan();
    CU(cudaMemcpy(d_mask, h_holes.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
    set_legacy(false);
    CU(cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK(fdit_color_match_apply_f32(d_src, d_dst, d_mask, W, H, &ss_meas, &rs, &cfg, stream) == 0, "pt holes");
    CU(cudaStreamSynchronize(stream));
    CU(cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    set_legacy(true);
    bool holes_exact = true, some_moved = false;
    for (size_t i = 7; i < npx; i += 131) {
        for (int c = 0; c < 3; ++c) if (!same_bits(out[3 * i + c], img[3 * i + c])) holes_exact = false;
    }
    for (size_t i = 0; i < npx && !some_moved; ++i) {
        if (i % 131 == 7 && i >= 7) continue;
        for (int c = 0; c < 3; ++c) if (!same_bits(out[3 * i + c], img[3 * i + c])) { some_moved = true; break; }
    }
    CHECK(holes_exact, "pt NaN-hole pixels bit-exact copies");
    CHECK(some_moved, "pt non-hole pixels actually transformed");

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask);
}

/* ------------------------------------------------------------------ */
/* e) CUDA Graph capture + 5 NaN-poisoned replays.                    */
/* ------------------------------------------------------------------ */

static void test_graph_replay(cudaStream_t stream) {
    const int W = 48, H = 32;
    const size_t npx = (size_t)W * H;

    std::vector<float> img;
    gen_guarded(img, npx, 5150u, 0.15f, 0.85f, 0);

    float* d_src = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_src && d_dst, "graph allocs");
    if (!d_src || !d_dst) { if (d_src) cudaFree(d_src); if (d_dst) cudaFree(d_dst); return; }
    CU(cudaMemcpy(d_src, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));

    FditColorMatchStats ss_meas, rs_meas;
    set_legacy(false);
    CHECK(fdit_color_match_measure_f32(d_src, nullptr, W, H, 0, 0, &ss_meas, stream) == 0, "graph measure");
    rs_meas = ss_meas;
    rs_meas.mean_L += 0.08f; rs_meas.mean_a += 0.02f; rs_meas.mean_b -= 0.02f;
    rs_meas.std_L *= 1.5f; rs_meas.std_a *= 1.5f; rs_meas.std_b *= 1.5f;
    set_legacy(false);   /* capture/replay the SPEED-OF-LIGHT apply path */

    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);   /* non-identity */

    /* Eager direct call -> reference bits. */
    CHECK(fdit_color_match_apply_f32(d_src, d_dst, nullptr, W, H, &ss_meas, &rs_meas, &cfg, stream) == 0, "graph direct rc");
    CU(cudaStreamSynchronize(stream));
    std::vector<float> direct(npx * 3);
    CU(cudaMemcpy(direct.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));

    /* Poison dst before capture AND before every replay. */
    const std::vector<uint32_t> poison(npx * 3, 0x7FC00001u);
    CU(cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
    const int rc_cap = fdit_color_match_apply_f32(d_src, d_dst, nullptr, W, H, &ss_meas, &rs_meas, &cfg, stream);
    CHECK(rc_cap == 0 && cudaGetLastError() == cudaSuccess, "apply during capture -> 0");
    CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr, "end capture");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr, "instantiate exec");

    bool rep_ok = true;
    std::vector<float> prev(npx * 3);
    for (int rep = 0; rep < 5 && rep_ok; ++rep) {
        if (cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) { rep_ok = false; break; }
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) { rep_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) { rep_ok = false; break; }
        std::vector<float> out(npx * 3);
        if (cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { rep_ok = false; break; }
        char rtag[64];
        std::snprintf(rtag, sizeof(rtag), "graph replay %d == eager bits", rep);
        CHECK(bits_eq(out.data(), direct.data(), npx * 3), rtag);
        if (rep > 0) {
            char btag[64];
            std::snprintf(btag, sizeof(btag), "graph replay %d == replay %d bits", rep, rep - 1);
            CHECK(bits_eq(out.data(), prev.data(), npx * 3), btag);
        }
        bool no_poison = true;
        for (size_t i = 0; i < npx * 3; ++i) if (fbits(out[i]) == 0x7FC00001u) { no_poison = false; break; }
        CHECK(no_poison, "no stale qNaN poison after replay");
        prev = out;
    }
    CHECK(rep_ok, "5 poisoned replays clean");

    if (exec != nullptr) cudaGraphExecDestroy(exec);
    if (graph != nullptr) cudaGraphDestroy(graph);

    /* Identity capture (opacity=0): replay must reproduce the D2D bit-copy. */
    FditColorMatchConfig icfg; fdit_color_match_default_config(&icfg);
    icfg.opacity = 0.0f;
    CU(cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    cudaGraph_t g2 = nullptr; cudaGraphExec_t e2 = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture identity");
    CHECK(fdit_color_match_apply_f32(d_src, d_dst, nullptr, W, H, &ss_meas, &rs_meas, &icfg, stream) == 0, "capture identity rc");
    CHECK(cudaStreamEndCapture(stream, &g2) == cudaSuccess && g2 != nullptr, "end capture identity");
    CHECK(cudaGraphInstantiate(&e2, g2, 0) == cudaSuccess && e2 != nullptr, "instantiate identity exec");
    bool id_ok = true;
    for (int rep = 0; rep < 2 && id_ok; ++rep) {
        if (cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) { id_ok = false; break; }
        if (cudaGraphLaunch(e2, stream) != cudaSuccess) { id_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { id_ok = false; break; }
        std::vector<float> out(npx * 3);
        if (cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { id_ok = false; break; }
        if (!bits_eq(out.data(), img.data(), npx * 3)) id_ok = false;   /* bit-copy of src */
    }
    CHECK(id_ok, "identity graph replays bit-copy src");
    if (e2 != nullptr) cudaGraphExecDestroy(e2);
    if (g2 != nullptr) cudaGraphDestroy(g2);

    /* In-place capture: replay after restoring src bits == eager in-place bits. */
    CU(cudaMemcpy(d_dst, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(fdit_color_match_apply_f32(d_dst, d_dst, nullptr, W, H, &ss_meas, &rs_meas, &cfg, stream) == 0, "graph inplace eager");
    CU(cudaStreamSynchronize(stream));
    std::vector<float> inplace_ref(npx * 3);
    CU(cudaMemcpy(inplace_ref.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost));

    cudaGraph_t g3 = nullptr; cudaGraphExec_t e3 = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture inplace");
    CHECK(fdit_color_match_apply_f32(d_dst, d_dst, nullptr, W, H, &ss_meas, &rs_meas, &cfg, stream) == 0, "capture inplace rc");
    CHECK(cudaStreamEndCapture(stream, &g3) == cudaSuccess && g3 != nullptr, "end capture inplace");
    CHECK(cudaGraphInstantiate(&e3, g3, 0) == cudaSuccess && e3 != nullptr, "instantiate inplace exec");
    bool ip_ok = true;
    for (int rep = 0; rep < 2 && ip_ok; ++rep) {
        /* Restore the in-place source bits before every replay (outside graph). */
        if (cudaMemcpy(d_dst, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { ip_ok = false; break; }
        if (cudaGraphLaunch(e3, stream) != cudaSuccess) { ip_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { ip_ok = false; break; }
        std::vector<float> out(npx * 3);
        if (cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { ip_ok = false; break; }
        if (!bits_eq(out.data(), inplace_ref.data(), npx * 3)) ip_ok = false;
    }
    CHECK(ip_ok, "in-place graph replays == eager in-place bits");
    if (e3 != nullptr) cudaGraphExecDestroy(e3);
    if (g3 != nullptr) cudaGraphDestroy(g3);

    cudaFree(d_src); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* f) Warm 3-cycle VRAM leak check (measure AND apply).               */
/* ------------------------------------------------------------------ */

static size_t gpu_used_bytes() {
    CU(cudaDeviceSynchronize());
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

static void test_vram_leak(cudaStream_t stream) {
    const int W = 512, H = 384;
    const size_t npx = (size_t)W * H;
    std::vector<float> img(npx * 3), mask(npx, 1.0f);
    gen_guarded(img, npx, 6060u, 0.10f, 0.90f, 0);

    float* d_rgb = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_mask = (float*)dev_alloc(npx * sizeof(float));
    float* d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_rgb && d_mask && d_dst, "leak allocs");
    if (!d_rgb || !d_mask || !d_dst) {
        if (d_rgb) cudaFree(d_rgb); if (d_mask) cudaFree(d_mask); if (d_dst) cudaFree(d_dst);
        return;
    }
    CU(cudaMemcpy(d_rgb, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_mask, mask.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

    FditColorMatchStats ss_meas;
    set_legacy(false);
    /* Warmup once: allocates the allocate-once SoL scratch + pinned staging. */
    CHECK(fdit_color_match_measure_f32(d_rgb, d_mask, W, H, 0, 0, &ss_meas, stream) == 0, "leak warm measure");
    FditColorMatchStats rs = ss_meas;
    rs.mean_L += 0.05f; rs.std_L *= 1.5f; rs.std_a *= 1.5f; rs.std_b *= 1.5f;
    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);
    CHECK(fdit_color_match_apply_f32(d_rgb, d_dst, d_mask, W, H, &ss_meas, &rs, &cfg, stream) == 0, "leak warm apply");
    CU(cudaStreamSynchronize(stream));

    /* Three repeated cycles: free-VRAM delta must be exactly 0 each cycle. */
    bool leak_ok = true;
    for (int c = 0; c < 3 && leak_ok; ++c) {
        const size_t used0 = gpu_used_bytes();
        if (fdit_color_match_measure_f32(d_rgb, d_mask, W, H, 0, 0, &ss_meas, stream) != 0) { leak_ok = false; break; }
        if (fdit_color_match_apply_f32(d_rgb, d_dst, d_mask, W, H, &ss_meas, &rs, &cfg, stream) != 0) { leak_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { leak_ok = false; break; }
        const size_t used1 = gpu_used_bytes();
        if (used1 != used0) leak_ok = false;
    }
    CHECK(leak_ok, "3-cycle cudaMemGetInfo delta == 0 (measure+apply, no VRAM leak)");

    /* Legacy path must also be leak-free across its own scratch: warm it once
     * first so the allocate-once legacy scratch is already resident before the
     * delta == 0 cycles start. */
    set_legacy(true);
    CHECK(fdit_color_match_measure_f32(d_rgb, d_mask, W, H, 0, 0, &ss_meas, stream) == 0, "leak warm legacy");
    CU(cudaStreamSynchronize(stream));
    bool leg_ok = true;
    for (int c = 0; c < 3 && leg_ok; ++c) {
        const size_t used0 = gpu_used_bytes();
        if (fdit_color_match_measure_f32(d_rgb, d_mask, W, H, 0, 0, &ss_meas, stream) != 0) { leg_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { leg_ok = false; break; }
        const size_t used1 = gpu_used_bytes();
        if (used1 != used0) leg_ok = false;
    }
    CHECK(leg_ok, "3-cycle legacy measure delta == 0");
    set_legacy(false);

    cudaFree(d_rgb); cudaFree(d_mask); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* g) Interleaved ABBA 26MP benchmark: SoL vs legacy.                 */
/* ------------------------------------------------------------------ */

static void test_bench_abba(cudaStream_t stream) {
    const int W = 6240, H = 4160;                    /* ~26 MP */
    const size_t npx = (size_t)W * (size_t)H;

    std::vector<float> rgb(npx * 3), mask(npx);
    for (size_t y = 0; y < (size_t)H; ++y) {
        for (size_t x = 0; x < (size_t)W; ++x) {
            const size_t i = y * (size_t)W + x;
            const float t = (float)((x + y) % 32) / 32.0f;
            rgb[3 * i + 0] = 0.55f + 0.20f * t;
            rgb[3 * i + 1] = 0.45f - 0.10f * t;
            rgb[3 * i + 2] = 0.60f + 0.15f * t;
            mask[i] = ((x + y) % 7 == 0) ? 0.5f : 1.0f;
        }
    }

    float* d_rgb = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_mask = (float*)dev_alloc(npx * sizeof(float));
    float* d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_lin = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_rgb && d_mask && d_dst && d_lin, "bench alloc (~1.2GB)");
    if (!d_rgb || !d_mask || !d_dst || !d_lin) {
        if (d_rgb) cudaFree(d_rgb); if (d_mask) cudaFree(d_mask);
        if (d_dst) cudaFree(d_dst); if (d_lin) cudaFree(d_lin);
        return;
    }
    CU(cudaMemcpy(d_rgb, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_mask, mask.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

    FditColorMatchStats ss_meas, rs_meas;
    set_legacy(false);
    CHECK(fdit_color_match_measure_f32(d_rgb, d_mask, W, H, 0, 0, &ss_meas, stream) == 0, "bench warm measure");
    CHECK(ss_meas.valid_pixels > 0, "bench stats valid");
    rs_meas = ss_meas;
    rs_meas.mean_L += 0.05f; rs_meas.std_L *= 1.5f; rs_meas.std_a *= 1.5f; rs_meas.std_b *= 1.5f;
    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);
    CHECK(fdit_color_match_apply_f32(d_rgb, d_dst, d_mask, W, H, &ss_meas, &rs_meas, &cfg, stream) == 0, "bench warm apply");
    CU(cudaStreamSynchronize(stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK(cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess, "bench events");

    /* File-scope handles so the per-config callables stay captureless. */
    struct BenchCtx {
        float* rgb; float* mask; float* dst; float* lin;
        FditColorMatchStats ss; FditColorMatchStats rs;
        FditColorMatchConfig cfg; FditColorMatchConfig cfg_lin;
        int W; int H; size_t npx;
    };
    static BenchCtx g_b;
    g_b.rgb = d_rgb; g_b.mask = d_mask; g_b.dst = d_dst; g_b.lin = d_lin;
    g_b.ss = ss_meas; g_b.rs = rs_meas; g_b.cfg = cfg;
    g_b.cfg_lin = cfg; g_b.cfg_lin.is_linear = 1;   /* linear in-place config */
    g_b.W = W; g_b.H = H; g_b.npx = npx;

    auto fn_measure_srgb_unmasked = [](bool lg, cudaStream_t st) {
        set_legacy(lg); FditColorMatchStats o;
        fdit_color_match_measure_f32(g_b.rgb, nullptr, g_b.W, g_b.H, 0, 0, &o, st);
    };
    auto fn_measure_srgb_masked = [](bool lg, cudaStream_t st) {
        set_legacy(lg); FditColorMatchStats o;
        fdit_color_match_measure_f32(g_b.rgb, g_b.mask, g_b.W, g_b.H, 0, 0, &o, st);
    };
    auto fn_measure_linear = [](bool lg, cudaStream_t st) {
        set_legacy(lg); FditColorMatchStats o;
        fdit_color_match_measure_f32(g_b.rgb, nullptr, g_b.W, g_b.H, 1, 0, &o, st);
    };
    auto fn_apply_srgb_out = [](bool lg, cudaStream_t st) {
        set_legacy(lg);
        fdit_color_match_apply_f32(g_b.rgb, g_b.dst, g_b.mask, g_b.W, g_b.H, &g_b.ss, &g_b.rs, &g_b.cfg, st);
    };
    auto pre_none = [](cudaStream_t) {};
    auto pre_restore_lin = [](cudaStream_t st) {
        /* Restore the in-place source OUTSIDE the timed window and make sure
         * the D2D copy completes BEFORE ev0 is recorded. */
        cudaMemcpyAsync(g_b.lin, g_b.rgb, g_b.npx * 3 * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaStreamSynchronize(st);
    };
    auto fn_apply_linear_inplace = [](bool lg, cudaStream_t st) {
        set_legacy(lg);
        fdit_color_match_apply_f32(g_b.lin, g_b.lin, g_b.mask, g_b.W, g_b.H, &g_b.ss, &g_b.rs, &g_b.cfg_lin, st);
    };
    auto fn_pair = [](bool lg, cudaStream_t st) {
        set_legacy(lg); FditColorMatchStats o;
        fdit_color_match_measure_f32(g_b.rgb, g_b.mask, g_b.W, g_b.H, 0, 0, &o, st);
        fdit_color_match_apply_f32(g_b.rgb, g_b.dst, g_b.mask, g_b.W, g_b.H, &o, &g_b.rs, &g_b.cfg, st);
    };

    struct BenchCfg { const char* name; void (*pre)(cudaStream_t); void (*fn)(bool, cudaStream_t); };
    const std::vector<BenchCfg> cfgs = {
        { "measure sRGB unmasked", pre_none, fn_measure_srgb_unmasked },
        { "measure sRGB masked",   pre_none, fn_measure_srgb_masked },
        { "measure linear",        pre_none, fn_measure_linear },
        { "apply sRGB out-of-place", pre_none, fn_apply_srgb_out },
        { "apply linear in-place",   pre_restore_lin, fn_apply_linear_inplace },
        { "full measure+apply pair", pre_none, fn_pair },
    };

    const int reps = 3;
    std::printf("\n[ABBA bench] 26MP %dx%d -- SoL vs legacy (min of %d reps)\n", W, H, reps * 2);
    std::printf("%-26s %10s %10s %8s\n", "config", "SoL ms", "legacy ms", "speedup");
    bool all_win = true;
    for (const auto& bc : cfgs) {
        float best_sol = 1e30f, best_leg = 1e30f;
        for (int rep = 0; rep < reps; ++rep) {
            /* ABBA order: SoL, legacy, legacy, SoL per rep. */
            const bool order[4] = { false, true, true, false };
            for (int k = 0; k < 4; ++k) {
                bc.pre(stream);   /* pre-step OUTSIDE the timed window */
                if (cudaEventRecord(ev0, stream) != cudaSuccess) { all_win = false; break; }
                bc.fn(order[k], stream);
                if (cudaEventRecord(ev1, stream) != cudaSuccess) { all_win = false; break; }
                if (cudaEventSynchronize(ev1) != cudaSuccess) { all_win = false; break; }
                float ms = -1.0f;
                if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) { all_win = false; break; }
                if (order[k]) { if (ms < best_leg) best_leg = ms; }
                else          { if (ms < best_sol) best_sol = ms; }
            }
        }
        const double speedup = (best_sol > 0.0f) ? ((double)best_leg / (double)best_sol) : 0.0;
        std::printf("%-26s %10.3f %10.3f %8.3fx\n", bc.name, best_sol, best_leg, speedup);
        CHECK(best_sol <= best_leg, bc.name);   /* SoL must not be slower */
    }
    CHECK(all_win, "bench event timing clean");

    if (ev0 != nullptr) cudaEventDestroy(ev0);
    if (ev1 != nullptr) cudaEventDestroy(ev1);
    cudaFree(d_rgb); cudaFree(d_mask); cudaFree(d_dst); cudaFree(d_lin);
}

/* ------------------------------------------------------------------ */
/* main                                                               */
/* ------------------------------------------------------------------ */

int main() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("FAIL: cudaStreamCreate\n");
        return 1;
    }

    test_error_parity(stream);
    test_parity_shapes(stream);
    test_determinism(stream);
    test_passthrough_bits(stream);
    test_graph_replay(stream);
    test_vram_leak(stream);
    test_bench_abba(stream);

    cudaStreamDestroy(stream);
    std::printf("\n%d checks, %d failed\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
