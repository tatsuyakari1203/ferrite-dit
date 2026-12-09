/* ============================================================================
 * test_color_match.cpp -- Wave FD-W23a standalone test suite.
 *
 *   a) POD layout (48B/40B, alignof 4) + default_config (NULL-safe).
 *   b) Full -1/-2 error-code matrix (NULL required ptrs incl. mask==NULL PASS,
 *      bad dims/overflow, invalid flags/cfg/stats/reserved, misaligned (<4B)
 *      pointers, partial overlaps; dst==src in-place PASS).
 *   c) measure stats & percentiles vs CPU reference (<3e-5), BOTH is_linear=0/1,
 *      with/without mask, invert_mask parity, all-zero-mask degenerate case.
 *   d) apply parity vs CPU float mirror (<3e-5), exact 0-ULP identity on
 *      opacity==0 / zero strengths / no-stats (uint32 bit compare incl. qNaN
 *      payloads), dst==src in-place bit parity, NaN/Inf mask -> weight 0
 *      bit-copy, 3e38f clamp-before-powf safety (finite outputs & stats).
 *   e) cross-frame transfer bringing shifted frame mean/std within 1% of ref.
 *   f) CUDA Graph capture/replay with 0x7FC00001u qNaN poison re-applied before
 *      capture AND before every replay; replay == direct call bit-exact.
 *   g) 26 MP (6240x4160) warm CUDA-event bench (measure < 2.5 ms, apply < 3.0 ms)
 *      + 3-cycle cudaMemGetInfo delta == 0 VRAM leak check after one warmup.
 *
 * All device memory goes through cudaMalloc + cudaMemcpyHostToDevice (never host
 * vector .data() passed straight to a kernel); byte counts always multiplied by
 * sizeof(T); NaN checks use std::isnan plus uint32_t bit compares.
 ==========================================================================*/

#include "fdit_color_match.h"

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

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = (a), _b = (b); \
    const double _e = std::fabs(_a - _b); \
    if (_e <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s err=%.3e tol=%.3e (line %d)\n", (msg), _e, (double)(tol), __LINE__); } \
} while (0)

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

static bool bits_eq(const float* A, const float* B, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t a, b;
        std::memcpy(&a, &A[i], 4);
        std::memcpy(&b, &B[i], 4);
        if (a != b) return false;
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* CPU mirror of the device math (float ops in identical order).      */
/* ------------------------------------------------------------------ */

static float m_clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

static float m_smoothstep(float e0, float e1, float x) {
    float t = m_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

static float m_srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}

static float m_linear_to_srgb(float c) {
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

static void m_oklab_from_linear(float r, float g, float b, float& L, float& a, float& bb) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = cbrtf(l), mc = cbrtf(m), sc = cbrtf(s);
    L   = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a   = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb  = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

static void m_linear_from_oklab(float L, float a, float b, float& r, float& g, float& bl) {
    const float lc = L + 0.3963377774f * a + 0.2158037573f * b;
    const float mc = L - 0.1055613458f * a - 0.0638541728f * b;
    const float sc = L - 0.0894841775f * a - 1.2914855480f * b;
    const float l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r  = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g  = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    bl = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* Effective mask weight: non-finite -> ALWAYS 0 regardless of invert.
 * mask==nullptr means "no optional mask" (uniform weight 1). */
static float m_weight(const std::vector<float>* mask, size_t i, int invert) {
    if (mask == nullptr) return 1.0f;
    const float mw = (*mask)[i];
    if (!std::isfinite(mw)) return 0.0f;
    float w = m_clamp01(mw);
    if (invert != 0) w = 1.0f - w;
    return w;
}

/* Deterministic measure CPU reference (double accumulation, pixel order). */
static FditColorMatchStats m_measure(
    const std::vector<float>& rgb, const std::vector<float>* mask,
    size_t npx, int is_linear, int invert_mask) {
    FditColorMatchStats out;
    std::memset(&out, 0, sizeof(out));
    double sw = 0, swL = 0, swLL = 0, swa = 0, swaa = 0, swb = 0, swbb = 0, scnt = 0;
    std::vector<int> hist(1024, 0);
    for (size_t i = 0; i < npx; ++i) {
        const float r = rgb[3 * i + 0], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) continue;
        const float w = m_weight(mask, i, invert_mask);
        if (!(w > 0.0f)) continue;
        float lr = m_clamp01(r), lg = m_clamp01(g), lb = m_clamp01(b);
        if (is_linear == 0) { lr = m_srgb_to_linear(lr); lg = m_srgb_to_linear(lg); lb = m_srgb_to_linear(lb); }
        float L, a, bb;
        m_oklab_from_linear(lr, lg, lb, L, a, bb);
        const double wd = (double)w;
        sw += wd; swL += wd * (double)L; swLL += wd * ((double)L * (double)L);
        swa += wd * (double)a; swaa += wd * ((double)a * (double)a);
        swb += wd * (double)bb; swbb += wd * ((double)bb * (double)bb);
        scnt += 1.0;
        int bin = (int)floorf(L * 1024.0f);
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
    out.mean_L = (float)meanL; out.std_L = (float)sqrt(varL);
    out.mean_a = (float)meanA; out.std_a = (float)sqrt(varA);
    out.mean_b = (float)meanB; out.std_b = (float)sqrt(varB);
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
                const double v = ((double)b2 + frac) / 1024.0;   /* identical to impl */
                return (float)v;
            }
            cum += cnt;
        }
        return (float)(1023 / 1024.0);   /* unreachable */
    };
    out.p05_L = pct(0.05); out.p50_L = pct(0.50); out.p95_L = pct(0.95);
    return out;
}

/* Deterministic apply CPU mirror replicating the kernel op-for-op. */
static void m_apply(
    const std::vector<float>& src, std::vector<float>& dst,
    const std::vector<float>* mask, size_t npx,
    const FditColorMatchStats& ss, const FditColorMatchStats& rs,
    const FditColorMatchConfig& cfg) {
    const bool no_stats = (ss.valid_pixels <= 0 || rs.valid_pixels <= 0);
    auto ratio = [&](float s_std, float r_std) -> float {
        if (s_std < 1e-5f) return 1.0f;
        return fminf(r_std / s_std, cfg.max_std_ratio);
    };
    const float rL = ratio(ss.std_L, rs.std_L), rA = ratio(ss.std_a, rs.std_a), rB = ratio(ss.std_b, rs.std_b);
    for (size_t i = 0; i < npx; ++i) {
        const float w = m_weight(mask, i, cfg.invert_mask);
        const float alpha = cfg.opacity * w;
        if (no_stats || !(alpha > 0.0f)) {
            std::memcpy(&dst[3 * i], &src[3 * i], 3 * sizeof(float));   /* bit-exact copy */
            continue;
        }
        const float sr = src[3 * i + 0], sg2 = src[3 * i + 1], sb = src[3 * i + 2];
        const float cvr = std::isfinite(sr) ? m_clamp01(sr) : 0.0f;   /* blend base */
        const float cvg = std::isfinite(sg2) ? m_clamp01(sg2) : 0.0f;
        const float cvb = std::isfinite(sb) ? m_clamp01(sb) : 0.0f;
        float r = cvr, g = cvg, b = cvb;
        if (cfg.is_linear == 0) { r = m_srgb_to_linear(r); g = m_srgb_to_linear(g); b = m_srgb_to_linear(b); }
        float L, a, bb;
        m_oklab_from_linear(r, g, b, L, a, bb);

        const float ramp = m_smoothstep(0.0f, 0.25f, L);
        const float atten = 1.0f - cfg.preserve_blacks * (1.0f - ramp);

        const float devL = L - ss.mean_L;
        const float tgtL = rs.mean_L + devL * (1.0f + cfg.contrast_strength * (rL - 1.0f));
        const float L_new = m_clamp01(L + (cfg.luma_strength * atten) * (tgtL - L));

        const float devA = a - ss.mean_a;
        const float tgtA = rs.mean_a + devA * rA;
        const float a_new = a + (cfg.chroma_strength * atten) * (tgtA - a);

        const float devB = bb - ss.mean_b;
        const float tgtB = rs.mean_b + devB * rB;
        const float b_new = bb + (cfg.chroma_strength * atten) * (tgtB - bb);

        float rr, gg, bbb;
        m_linear_from_oklab(L_new, a_new, b_new, rr, gg, bbb);
        bool ok = (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f && bbb >= 0.0f && bbb <= 1.0f);
        if (!ok) {
            float lo = 0.0f, hi = 1.0f;   /* lo always valid (achromatic gray) */
            for (int it = 0; it < 18; ++it) {
                const float t = 0.5f * (lo + hi);
                m_linear_from_oklab(L_new, a_new * t, b_new * t, rr, gg, bbb);
                if (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f && bbb >= 0.0f && bbb <= 1.0f) lo = t; else hi = t;
            }
            m_linear_from_oklab(L_new, a_new * lo, b_new * lo, rr, gg, bbb);
        }
        if (cfg.is_linear == 0) { rr = m_linear_to_srgb(rr); gg = m_linear_to_srgb(gg); bbb = m_linear_to_srgb(bbb); }
        rr = m_clamp01(rr); gg = m_clamp01(gg); bbb = m_clamp01(bbb);
        dst[3 * i + 0] = cvr * (1.0f - alpha) + rr * alpha;
        dst[3 * i + 1] = cvg * (1.0f - alpha) + gg * alpha;
        dst[3 * i + 2] = cvb * (1.0f - alpha) + bbb * alpha;
    }
}

/* Deterministic LCG image generator: values in [lo,hi]; keeps OKLab-L away from
 * histogram bin boundaries so host/device percentile parity is exact despite
 * libm ulp differences between host powf/cbrtf and device ones. */
static void gen_image(std::vector<float>& rgb, size_t npx, uint32_t seed, float lo, float hi) {
    rgb.assign(npx * 3, 0.0f);
    uint32_t s = seed ? seed : 1u;
    auto nxt = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };   /* 24-bit */
    for (size_t i = 0; i < npx; ++i) {
        for (int tries = 0; tries < 128; ++tries) {
            const float r = lo + (hi - lo) * ((float)nxt() / 16777216.0f);
            const float g = lo + (hi - lo) * ((float)nxt() / 16777216.0f);
            const float b = lo + (hi - lo) * ((float)nxt() / 16777216.0f);
            float lr = m_srgb_to_linear(m_clamp01(r)), lg = m_srgb_to_linear(m_clamp01(g)), lb = m_srgb_to_linear(m_clamp01(b));
            float L, a, bb;
            m_oklab_from_linear(lr, lg, lb, L, a, bb);
            const double f = (double)L * 1024.0;
            const double frac = f - floor(f);
            if ((frac > 0.02 && frac < 0.98) || tries == 127) {   /* generic bin position */
                rgb[3 * i + 0] = r; rgb[3 * i + 1] = g; rgb[3 * i + 2] = b;
                break;
            }
        }
    }
}

static void stats_finite_ok(const FditColorMatchStats& s, const char* tag) {
    bool ok = std::isfinite(s.mean_L) && std::isfinite(s.std_L) && std::isfinite(s.mean_a) &&
              std::isfinite(s.std_a) && std::isfinite(s.mean_b) && std::isfinite(s.std_b) &&
              std::isfinite(s.p05_L) && std::isfinite(s.p50_L) && std::isfinite(s.p95_L);
    CHECK(ok, tag);
}

/* Compare device stats vs CPU mirror: every field within tol, counts exact. */
static void compare_stats(const FditColorMatchStats& got, const FditColorMatchStats& ref,
                          const char* tag, double tol) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s valid_pixels", tag);
    CHECK(got.valid_pixels == ref.valid_pixels, buf);
    std::snprintf(buf, sizeof(buf), "%s mean_L", tag);   CHECK_NEAR(got.mean_L, ref.mean_L, tol, buf);
    std::snprintf(buf, sizeof(buf), "%s std_L", tag);    CHECK_NEAR(got.std_L, ref.std_L, tol, buf);
    std::snprintf(buf, sizeof(buf), "%s mean_a", tag);   CHECK_NEAR(got.mean_a, ref.mean_a, tol, buf);
    std::snprintf(buf, sizeof(buf), "%s std_a", tag);    CHECK_NEAR(got.std_a, ref.std_a, tol, buf);
    std::snprintf(buf, sizeof(buf), "%s mean_b", tag);   CHECK_NEAR(got.mean_b, ref.mean_b, tol, buf);
    std::snprintf(buf, sizeof(buf), "%s std_b", tag);    CHECK_NEAR(got.std_b, ref.std_b, tol, buf);
    std::snprintf(buf, sizeof(buf), "%s p05_L", tag);    CHECK_NEAR(got.p05_L, ref.p05_L, tol, buf);
    std::snprintf(buf, sizeof(buf), "%s p50_L", tag);    CHECK_NEAR(got.p50_L, ref.p50_L, tol, buf);
    std::snprintf(buf, sizeof(buf), "%s p95_L", tag);    CHECK_NEAR(got.p95_L, ref.p95_L, tol, buf);
}

/* ------------------------------------------------------------------ */
/* a) POD layout + defaults                                            */
/* ------------------------------------------------------------------ */

static void test_layout_defaults() {
    CHECK(sizeof(FditColorMatchStats) == 48, "stats is 48 bytes");
    CHECK(sizeof(FditColorMatchConfig) == 40, "config is 40 bytes");

    FditColorMatchConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_color_match_default_config(&cfg);
    CHECK_NEAR(cfg.luma_strength, 0.85f, 1e-6, "default luma_strength");
    CHECK_NEAR(cfg.chroma_strength, 0.85f, 1e-6, "default chroma_strength");
    CHECK_NEAR(cfg.contrast_strength, 0.75f, 1e-6, "default contrast_strength");
    CHECK_NEAR(cfg.max_std_ratio, 2.0f, 1e-6, "default max_std_ratio");
    CHECK_NEAR(cfg.preserve_blacks, 0.5f, 1e-6, "default preserve_blacks");
    CHECK_NEAR(cfg.opacity, 1.0f, 1e-6, "default opacity");
    CHECK(cfg.is_linear == 0 && cfg.invert_mask == 0, "default flags zeroed");
    CHECK(cfg.reserved[0] == 0 && cfg.reserved[1] == 0, "default reserved zeroed");

    fdit_color_match_default_config(nullptr);   /* NULL-safe no-op */
    ++g_pass;
}

/* ------------------------------------------------------------------ */
/* b) error matrix                                                      */
/* ------------------------------------------------------------------ */

static void cfg_mut_luma(FditColorMatchConfig* c)     { c->luma_strength = NAN; }
static void cfg_mut_chroma(FditColorMatchConfig* c)   { c->chroma_strength = 1.5f; }
static void cfg_mut_contrast(FditColorMatchConfig* c) { c->contrast_strength = -0.1f; }
static void cfg_mut_ratio_lo(FditColorMatchConfig* c) { c->max_std_ratio = 0.5f; }
static void cfg_mut_ratio_hi(FditColorMatchConfig* c) { c->max_std_ratio = 4.5f; }
static void cfg_mut_pb(FditColorMatchConfig* c)       { c->preserve_blacks = NAN; }
static void cfg_mut_opacity(FditColorMatchConfig* c)  { c->opacity = 1.5f; }
static void cfg_mut_linear(FditColorMatchConfig* c)   { c->is_linear = 7; }
static void cfg_mut_invert(FditColorMatchConfig* c)   { c->invert_mask = 3; }
static void cfg_mut_res0(FditColorMatchConfig* c)     { c->reserved[0] = 9; }
static void cfg_mut_res1(FditColorMatchConfig* c)     { c->reserved[1] = -2; }

static void st_mut_mean_nan(FditColorMatchStats* s)   { s->mean_L = NAN; }
static void st_mut_std_neg(FditColorMatchStats* s)    { s->std_a = -1.0f; }
static void st_mut_pct_inf(FditColorMatchStats* s)    { s->p95_L = INFINITY; }
static void st_mut_vpx_neg(FditColorMatchStats* s)    { s->valid_pixels = -1; }

struct CfgMut  { void (*fn)(FditColorMatchConfig*); const char* tag; };
struct StMut   { void (*fn)(FditColorMatchStats*);  const char* tag; };

static std::vector<CfgMut> cfg_muts();   /* fwd decls (defined after test_errors) */
static std::vector<StMut>  st_muts();

static void test_errors(cudaStream_t stream) {
    const int W = 8;
    const int H = 6;
    const size_t npx = (size_t)W * (size_t)H;

    /* One combined buffer lets us build overlapping ranges cheaply:
     *   [0 .. npx*3 floats)      = rgb/src region
     *   [npx*3 .. npx*3+npx+16)  = dst/mask regions                */
    const size_t big_floats = npx * 3 + npx + 16;
    float* d_big = (float*)dev_alloc(big_floats * sizeof(float));
    CHECK(d_big != nullptr, "error-matrix alloc");
    if (d_big == nullptr) return;

    std::vector<float> h_rgb(npx * 3, 0.5f);
    CHECK(cudaMemcpy(d_big, h_rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d rgb");

    float* d_rgb = d_big;                 /* rgb/src base            */
    float* d_dst_sep = d_big + npx * 3;   /* disjoint dst region     */

    /* named pointers keep every check below short and distinct */
    const float* p_null = nullptr;
    const float* p_mask_in_rgb = d_rgb + 4;               /* mask range starts inside rgb bytes */
    const float* p_src_mis = (const float*)((const char*)d_rgb + 1);
    float* p_dst_mis = (float*)((char*)d_dst_sep + 3);
    float* p_ov_src = d_big + npx * 3 - 8;                /* partial-overlap pair: last 4 floats shared */
    float* p_ov_dst = d_big + npx * 3 - 4;
    float* p_mask_in_dst = d_dst_sep + 4;                 /* mask range starts inside dst bytes */

    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);
    FditColorMatchStats ss, rs;
    std::memset(&ss, 0, sizeof(ss)); std::memset(&rs, 0, sizeof(rs));
    ss.valid_pixels = rs.valid_pixels = (int32_t)npx;

    FditColorMatchStats tmp;
    auto mcall = [&](const float* rgbp, const float* maskp, int w, int h, int il, int iv) -> int32_t {
        std::memset(&tmp, 0, sizeof(tmp));
        return fdit_color_match_measure_f32(rgbp, maskp, w, h, il, iv, &tmp, stream);
    };
    auto acall = [&](const float* sp, float* dp, const float* mp, int w, int h) -> int32_t {
        return fdit_color_match_apply_f32(sp, dp, mp, w, h, &ss, &rs, &cfg, stream);
    };

    /* --- measure: NULL required ptrs; mask==NULL must be ACCEPTED ------- */
    CHECK(mcall(p_null, d_dst_sep, W, H, 0, 0) == -1, "measure NULL rgb -> -1");
    CHECK(fdit_color_match_measure_f32(d_rgb, nullptr, W, H, 0, 0, nullptr, stream) == -1, "measure NULL stats -> -1");
    CHECK(mcall(d_rgb, p_null, W, H, 0, 0) == 0, "measure mask==NULL accepted");

    struct MCase { const float* rgb; const float* mask; int w; int h; int il; int iv; const char* tag; };
    const MCase mcases[] = {
        { d_rgb, p_null, 0, H, 0, 0, "measure w=0" },
        { d_rgb, p_null, W, -3, 0, 0, "measure h<0" },
        { d_rgb, p_null, 65536, 65536, 0, 0, "measure overflow" },
        { d_rgb, p_null, W, H, 2, 0, "measure is_linear=2" },
        { d_rgb, p_null, W, H, 0, -1, "measure invert=-1" },
        { p_src_mis, p_null, W, H, 0, 0, "measure misaligned rgb" },
        { d_rgb, (const float*)((const char*)d_dst_sep + 2), W, H, 0, 0, "measure misaligned mask" },
        { d_rgb, p_mask_in_rgb, W, H, 0, 0, "measure rgb/mask overlap" },
    };
    for (const auto& cse : mcases) {
        CHECK(mcall(cse.rgb, cse.mask, cse.w, cse.h, cse.il, cse.iv) == -2, cse.tag);
    }

    /* --- apply: NULL required ptrs --------------------------------------- */
    CHECK(acall(p_null, d_dst_sep, nullptr, W, H) == -1, "apply NULL src -> -1");
    CHECK(acall(d_rgb, nullptr, nullptr, W, H) == -1, "apply NULL dst -> -1");
    CHECK(fdit_color_match_apply_f32(d_rgb, d_dst_sep, nullptr, W, H, nullptr, &rs, &cfg, stream) == -1, "apply NULL src_stats -> -1");
    CHECK(fdit_color_match_apply_f32(d_rgb, d_dst_sep, nullptr, W, H, &ss, nullptr, &cfg, stream) == -1, "apply NULL ref_stats -> -1");
    CHECK(fdit_color_match_apply_f32(d_rgb, d_dst_sep, nullptr, W, H, &ss, &rs, nullptr, stream) == -1, "apply NULL cfg -> -1");

    /* --- apply: dims / alignment / overlaps ------------------------------- */
    CHECK(acall(d_rgb , d_dst_sep , p_null , 0 , H) == -2 , "apply w=0 -> -2");
    CHECK(acall(d_rgb , d_dst_sep , p_null , -5 , H) == -2 , "apply w<0 -> -2");
    CHECK(acall(d_rgb , d_dst_sep , p_null , 65536 , 65536) == -2 , "apply overflow -> -2");
    CHECK(acall(p_src_mis , d_dst_sep , p_null , W , H) == -2 , "apply misaligned src -> -2");
    CHECK(acall(d_rgb , p_dst_mis , p_null , W , H) == -2 , "apply misaligned dst -> -2");
    CHECK(acall(p_ov_src , p_ov_dst , p_null , W , H) == -2 , "apply partial overlap -> -2");
    CHECK(acall(d_rgb , d_dst_sep , p_mask_in_rgb , W , H) == -2 , "apply mask/src overlap -> -2");
    CHECK(acall(d_rgb , d_dst_sep , p_mask_in_dst , W , H) == -2 , "apply mask/dst overlap -> -2");

    /* --- apply: invalid cfg fields (table-driven mutators) ---------------- */
    for (const auto& cm : cfg_muts()) {
        FditColorMatchConfig bad; fdit_color_match_default_config(&bad);
        cm.fn(&bad);
        CHECK(fdit_color_match_apply_f32(d_rgb, d_dst_sep, nullptr, W, H, &ss, &rs, &bad, stream) == -2,
              cm.tag);
    }

    /* --- apply: invalid stats fields -------------------------------------- */
    for (const auto& sm : st_muts()) {
        FditColorMatchStats bad_src = ss; sm.fn(&bad_src);
        FditColorMatchStats bad_ref = rs; sm.fn(&bad_ref);
        const int rc_s = fdit_color_match_apply_f32(d_rgb, d_dst_sep, nullptr, W, H,
                                                    &bad_src, &rs, &cfg, stream);
        const int rc_r = fdit_color_match_apply_f32(d_rgb, d_dst_sep, nullptr, W, H,
                                                    &ss, &bad_ref, &cfg, stream);
        CHECK(rc_s == -2 && rc_r == -2, sm.tag);
    }

    /* exact in-place dst==src aliasing must PASS validation */
    CHECK(acall(d_rgb, d_rgb, nullptr, W, H) == 0, "apply dst==src accepted");

    cudaFree(d_big);
}

/* Table helpers defined below test_errors (kept out of its body for clarity). */
static std::vector<CfgMut> cfg_muts() {
    return {
        { cfg_mut_luma,     "cfg NaN luma_strength" },
        { cfg_mut_chroma,   "cfg chroma_strength>1" },
        { cfg_mut_contrast, "cfg contrast_strength<0" },
        { cfg_mut_ratio_lo, "cfg max_std_ratio<1" },
        { cfg_mut_ratio_hi, "cfg max_std_ratio>4" },
        { cfg_mut_pb,       "cfg NaN preserve_blacks" },
        { cfg_mut_opacity,  "cfg opacity>1" },
        { cfg_mut_linear,   "cfg is_linear=7" },
        { cfg_mut_invert,   "cfg invert_mask=3" },
        { cfg_mut_res0,     "cfg reserved[0]!=0" },
        { cfg_mut_res1,     "cfg reserved[1]!=0" },
    };
}

static std::vector<StMut> st_muts() {
    return {
        { st_mut_mean_nan, "stats NaN mean_L" },
        { st_mut_std_neg,  "stats negative std_a" },
        { st_mut_pct_inf,  "stats Inf p95_L" },
        { st_mut_vpx_neg,  "stats valid_pixels<0" },
    };
}

/* ------------------------------------------------------------------ */
/* c) small-image stats parity                                         */
/* ------------------------------------------------------------------ */

static bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

static void test_small(cudaStream_t stream) {
    const int W = 64;
    const int H = 48;
    const size_t npx = (size_t)W * (size_t)H;

    std::vector<float> rgb_a(npx * 3), rgb_b(npx * 3);
    gen_image(rgb_a, npx, 11u, 0.10f, 0.90f);
    gen_image(rgb_b, npx, 77u, 0.05f, 0.60f);

    float* d_a = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_b = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_mask = (float*)dev_alloc(npx * sizeof(float));
    CHECK(d_a && d_b && d_mask, "small stats allocs");
    if (!d_a || !d_b || !d_mask) {
        if (d_a) cudaFree(d_a);
        if (d_b) cudaFree(d_b);
        if (d_mask) cudaFree(d_mask);
        return;
    }

    CHECK(cudaMemcpy(d_a, rgb_a.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d a");
    CHECK(cudaMemcpy(d_b, rgb_b.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d b");

    /* Full mask with NaN holes: non-finite entries count as weight 0. */
    std::vector<float> h_mask(npx, 1.0f);
    for (size_t i = 7; i < npx; i += 131) h_mask[i] = NAN;
    CHECK(cudaMemcpy(d_mask, h_mask.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d mask");

    FditColorMatchStats sa0, sa1, sb0;
    CHECK(fdit_color_match_measure_f32(d_a, d_mask, W, H, 0, 0, &sa0, stream) == 0, "measure a sRGB");
    CHECK(fdit_color_match_measure_f32(d_a, d_mask, W, H, 1, 0, &sa1, stream) == 0, "measure a linear");
    CHECK(fdit_color_match_measure_f32(d_b, nullptr, W, H, 0, 0, &sb0, stream) == 0, "measure b maskless");

    compare_stats(sa0, m_measure(rgb_a, &h_mask, npx, 0, 0), "stats a sRGB", 3e-5);
    compare_stats(sa1, m_measure(rgb_a, &h_mask, npx, 1, 0), "stats a linear", 3e-5);
    compare_stats(sb0, m_measure(rgb_b, nullptr, npx, 0, 0), "stats b maskless", 3e-5);

    /* invert_mask parity on a partial mask. */
    std::vector<float> h_partial(npx);
    for (size_t i = 0; i < npx; ++i) h_partial[i] = (i % 3 == 0) ? 1.0f : 0.25f;
    CHECK(cudaMemcpy(d_mask, h_partial.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d partial");
    FditColorMatchStats pinv;
    CHECK(fdit_color_match_measure_f32(d_a, d_mask, W, H, 0, 1, &pinv, stream) == 0, "measure inverted");
    compare_stats(pinv, m_measure(rgb_a, &h_partial, npx, 0, 1), "stats inverted", 3e-5);

    /* All-zero mask: degenerate zeros everywhere. */
    std::vector<float> h_zero(npx);
    std::fill(h_zero.begin(), h_zero.end(), 0.0f);
    CHECK(cudaMemcpy(d_mask, h_zero.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d zero mask");
    FditColorMatchStats zst;
    std::memset(&zst, 7, sizeof(zst));
    CHECK(fdit_color_match_measure_f32(d_a, d_mask, W, H, 0, 0, &zst, stream) == 0, "measure zero-mask rc");
    CHECK(zst.valid_pixels == 0 && zst.mean_L == 0.0f && zst.std_L == 0.0f &&
          zst.p95_L == 0.0f && zst.reserved[0] == 0 && zst.reserved[1] == 0,
          "zero-mask stats are zero");

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_mask);
}

/* ------------------------------------------------------------------ */
/* d) apply parity + identity bit-exactness + extreme-value safety     */
/* ------------------------------------------------------------------ */

static void test_apply_parity(cudaStream_t stream) {
    const int W = 64;
    const int H = 48;
    const size_t npx = (size_t)W * (size_t)H;

    std::vector<float> rgb(npx * 3), rgb_ref(npx * 3);
    gen_image(rgb, npx, 23u, 0.12f, 0.88f);
    gen_image(rgb_ref, npx, 91u, 0.20f, 0.75f);

    /* Mask with NaN holes: those pixels must be weight-0 bit copies. */
    std::vector<float> h_mask(npx, 1.0f);
    for (size_t i = 7; i < npx; i += 131) h_mask[i] = NAN;

    float* d_src = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_mask = (float*)dev_alloc(npx * sizeof(float));
    float* d_ref = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_src && d_dst && d_mask && d_ref, "parity allocs");
    if (!d_src || !d_dst || !d_mask || !d_ref) {
        if (d_src) { cudaFree(d_src); }
        if (d_dst) { cudaFree(d_dst); }
        if (d_mask) { cudaFree(d_mask); }
        if (d_ref) { cudaFree(d_ref); }
        return;
    }

    CHECK(cudaMemcpy(d_src, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d src");
    CHECK(cudaMemcpy(d_ref, rgb_ref.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d ref");
    CHECK(cudaMemcpy(d_mask, h_mask.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d mask");

    FditColorMatchStats ss, rs;
    CHECK(fdit_color_match_measure_f32(d_src, nullptr, W, H, 0, 0, &ss, stream) == 0, "parity measure src");
    CHECK(fdit_color_match_measure_f32(d_ref, nullptr, W, H, 0, 0, &rs, stream) == 0, "parity measure ref");

    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);
    std::vector<float> cpu(npx * 3), gpu(npx * 3);

    auto run_case = [&](int linear_mode, float opacity, const char* tag) {
        cfg.is_linear = linear_mode;
        cfg.opacity = opacity;
        CHECK(fdit_color_match_apply_f32(d_src, d_dst, d_mask, W, H, &ss, &rs, &cfg, stream) == 0, tag);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);
        CHECK(cudaMemcpy(gpu.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, tag);
        m_apply(rgb, cpu, &h_mask, npx, ss, rs, cfg);
        double max_err = 0.0;
        bool fin = true;
        for (size_t i = 0; i < npx * 3; ++i) {
            if (!std::isfinite(gpu[i])) { fin = false; break; }
            max_err = fmax(max_err, fabs((double)gpu[i] - (double)cpu[i]));
        }
        CHECK(fin, tag);
        CHECK_NEAR(max_err, 0.0, 3e-5, tag);
    };

    run_case(0, 1.0f, "apply parity sRGB");
    const std::vector<float> inplace_ref = gpu;   /* saved for in-place comparison */
    run_case(1, 1.0f, "apply parity linear");
    run_case(0, 0.5f, "apply parity half-opacity");

    /* NaN-mask holes: bit-exact source copies even at full opacity. */
    cfg.opacity = 1.0f;
    cfg.is_linear = 0;
    CHECK(fdit_color_match_apply_f32(d_src, d_dst, d_mask, W, H, &ss, &rs, &cfg, stream) == 0, "holes rc");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "holes sync");
    CHECK(cudaMemcpy(gpu.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "holes readback");
    bool holes_exact = true;
    for (size_t i = 7; i < npx; i += 131) {
        for (int c = 0; c < 3; ++c) {
            if (!same_bits(gpu[3 * i + c], rgb[3 * i + c])) holes_exact = false;
        }
    }
    CHECK(holes_exact, "NaN-mask pixels bit-exact copy");

    /* In-place dst==src must equal the out-of-place result bit-for-bit. */
    CHECK(fdit_color_match_apply_f32(d_src, d_src, d_mask, W, H, &ss, &rs, &cfg, stream) == 0, "in-place rc");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "in-place sync");
    CHECK(cudaMemcpy(gpu.data(), d_src, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "in-place readback");
    CHECK(bits_eq(gpu.data(), inplace_ref.data(), npx * 3), "in-place == out-of-place bits");

    /* Reload pristine source for the identity tests below. */
    CHECK(cudaMemcpy(d_src, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "reload src");

    /* --- identity paths: bit-exact uint32 copies over poisoned dst ------- */
    const std::vector<uint32_t> poison_bits(npx * 3, 0x7FC00001u);

    auto check_identity = [&](const FditColorMatchConfig& icfg,
                              const FditColorMatchStats& a_st,
                              const FditColorMatchStats& b_st,
                              const char* tag) {
        CHECK(cudaMemcpy(d_dst, poison_bits.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess, tag);
        CHECK(fdit_color_match_apply_f32(d_src, d_dst, d_mask, W, H, &a_st, &b_st, &icfg, stream) == 0, tag);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);
        CHECK(cudaMemcpy(gpu.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, tag);
        bool ok = true;
        for (size_t i = 0; i < npx * 3; ++i) {
            if (!same_bits(gpu[i], rgb[i])) { ok = false; break; }
        }
        CHECK(ok, tag);
    };

    FditColorMatchConfig op0; fdit_color_match_default_config(&op0);
    op0.opacity = 0.0f;
    check_identity(op0, ss, rs, "opacity=0 bit-exact");

    FditColorMatchConfig zs; fdit_color_match_default_config(&zs);
    zs.luma_strength = 0.0f;
    zs.chroma_strength = 0.0f;
    zs.contrast_strength = 0.0f;
    check_identity(zs, ss, rs, "zero-strength bit-exact");

    /* no-stats identity (valid_pixels == 0 on the source side). */
    FditColorMatchStats empty;
    std::memset(&empty, 0, sizeof(empty));
    empty.valid_pixels = 0;
    FditColorMatchConfig ns_cfg; fdit_color_match_default_config(&ns_cfg);
    check_identity(ns_cfg, empty, rs, "no-stats bit-exact");

    /* --- 3e38f / Inf / NaN safety ---------------------------------------- */
    std::vector<float> ext = rgb;
    for (size_t i = 0; i < npx * 3; ++i) {
        if (i % 61 == 0) ext[i] = 3e38f;
        else if (i % 53 == 0) ext[i] = INFINITY;
        else if (i % 47 == 0) ext[i] = NAN;
    }
    float* d_ext = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_ext != nullptr, "extreme alloc");
    if (d_ext != nullptr) {
        CHECK(cudaMemcpy(d_ext, ext.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d extreme");
        FditColorMatchStats ext_st;
        CHECK(fdit_color_match_measure_f32(d_ext, nullptr, W, H, 0, 0, &ext_st, stream) == 0, "measure extreme rc");
        stats_finite_ok(ext_st, "extreme stats finite");
        FditColorMatchConfig ecfg; fdit_color_match_default_config(&ecfg);
        CHECK(fdit_color_match_apply_f32(d_ext, d_dst, nullptr, W, H, &ext_st, &rs, &ecfg, stream) == 0, "apply extreme rc");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "extreme sync");
        CHECK(cudaMemcpy(gpu.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "extreme readback");
        bool range_ok = true;
        for (size_t i = 0; i < npx * 3; ++i) {
            const float v = gpu[i];
            if (!(std::isfinite(v) && v >= -1e-6f && v <= 1.0f + 1e-6f)) { range_ok = false; break; }
        }
        CHECK(range_ok, "extreme outputs clamped finite in [0,1]");
        cudaFree(d_ext);
    }

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_ref);
}

/* ------------------------------------------------------------------ */
/* e) cross-frame transfer: shifted frame mean/std within 1% of ref    */
/* ------------------------------------------------------------------ */

static void test_transfer(cudaStream_t stream) {
    const int W = 96;
    const int H = 64;
    const size_t npx = (size_t)W * (size_t)H;

    /* Near-neutral images with small chroma jitter: gamut-safe shifts and
     * nonzero chroma stds above the 1e-5 degenerate guard. */
    auto gen_neutral = [&](std::vector<float>& img, uint32_t seed, float base) {
        img.assign(npx * 3, base);
        uint32_t s = seed ? seed : 1u;
        auto nxt = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
        for (size_t i = 0; i < npx; ++i) {
            const float lum = base + ((float)nxt() / 16777216.0f - 0.5f) * 0.30f;
            const float jr = ((float)nxt() / 16777216.0f - 0.5f) * 0.04f;
            const float jg = ((float)nxt() / 16777216.0f - 0.5f) * 0.04f;
            const float jb = ((float)nxt() / 16777216.0f - 0.5f) * 0.04f;
            img[3 * i + 0] = m_clamp01(lum + jr);
            img[3 * i + 1] = m_clamp01(lum + jg);
            img[3 * i + 2] = m_clamp01(lum + jb);
        }
    };

    std::vector<float> img_src(npx * 3), img_ref(npx * 3);
    gen_neutral(img_src, 31u, 0.50f);
    gen_neutral(img_ref, 57u, 0.62f);

    float* d_src = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_ref = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_out = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_src && d_ref && d_out, "transfer allocs");
    if (!d_src || !d_ref || !d_out) {
        if (d_src) { cudaFree(d_src); }
        if (d_ref) { cudaFree(d_ref); }
        if (d_out) { cudaFree(d_out); }
        return;
    }
    CHECK(cudaMemcpy(d_src, img_src.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d src");
    CHECK(cudaMemcpy(d_ref, img_ref.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "h2d ref");

    FditColorMatchStats ss, rs_meas;
    CHECK(fdit_color_match_measure_f32(d_src, nullptr, W, H, 0, 0, &ss, stream) == 0, "transfer measure src");
    CHECK(fdit_color_match_measure_f32(d_ref, nullptr, W, H, 0, 0, &rs_meas, stream) == 0, "transfer measure ref");

    /* Synthetic reference stats: means taken from the measured ref frame,
     * stds scaled exact factors of the SRC stds (all factors <= max_ratio),
     * so the clamped ratios reproduce the constructed stds exactly. */
    FditColorMatchStats rs_ref = rs_meas;
    rs_ref.std_L *= 1.5f;
    rs_ref.std_a *= 1.5f;
    rs_ref.std_b *= 1.5f;

    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);
    cfg.luma_strength = 1.0f;
    cfg.chroma_strength = 1.0f;
    cfg.contrast_strength = 1.0f;   /* deviations scale by clamped ratio -> exact std match */
    cfg.preserve_blacks = 0.0f;     /* no attenuation: full-strength transfer                */

    CHECK(fdit_color_match_apply_f32(d_src, d_out, nullptr, W, H, &ss, &rs_ref, &cfg, stream) == 0, "transfer apply rc");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "transfer sync");

    FditColorMatchStats ts;
    CHECK(fdit_color_match_measure_f32(d_out, nullptr, W, H, 0, 0, &ts, stream) == 0, "transfer re-measure rc");

    auto within_1pct = [](double got, double want) {
        const double diff = fabs(got - want);
        return diff <= 0.01 * fabs(want) + 1e-6;
    };
    CHECK(within_1pct(ts.mean_L, rs_ref.mean_L), "transfer mean_L within 1% of ref");
    CHECK(within_1pct(ts.mean_a, rs_ref.mean_a), "transfer mean_a within 1% of ref");
    CHECK(within_1pct(ts.mean_b, rs_ref.mean_b), "transfer mean_b within 1% of ref");
    CHECK(within_1pct(ts.std_L, rs_ref.std_L), "transfer std_L within 1% of ref");
    CHECK(within_1pct(ts.std_a, rs_ref.std_a), "transfer std_a within 1% of ref");
    CHECK(within_1pct(ts.std_b, rs_ref.std_b), "transfer std_b within 1% of ref");

    /* Sanity: the frame actually moved toward the brighter reference. */
    CHECK(ts.mean_L > ss.mean_L + 0.02, "transfer shifted luminance up");

    cudaFree(d_src); cudaFree(d_ref); cudaFree(d_out);
}

/* ------------------------------------------------------------------ */
/* f) CUDA Graph capture/replay with qNaN poison                       */
/* ------------------------------------------------------------------ */

static void test_graph(cudaStream_t stream) {
    const int W = 48;
    const int H = 32;
    const size_t npx = (size_t)W * (size_t)H;

    std::vector<float> img(npx * 3);
    gen_image(img, npx, 5u, 0.15f, 0.85f);

    float* d_src = (float*)dev_alloc(npx * 3 * sizeof(float));
    float* d_dst = (float*)dev_alloc(npx * 3 * sizeof(float));
    CHECK(d_src && d_dst, "graph allocs");
    if (!d_src || !d_dst) {
        if (d_src) { cudaFree(d_src); }
        if (d_dst) { cudaFree(d_dst); }
        return;
    }
    CHECK(cudaMemcpy(d_src, img.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "graph h2d src");

    FditColorMatchStats ss, rs;
    CHECK(fdit_color_match_measure_f32(d_src, nullptr, W, H, 0, 0, &ss, stream) == 0, "graph measure");
    rs = ss;
    rs.mean_L += 0.08f;
    rs.mean_a += 0.02f;
    rs.mean_b -= 0.02f;
    rs.std_L *= 1.5f;
    rs.std_a *= 1.5f;
    rs.std_b *= 1.5f;

    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);   /* non-identity */

    /* Direct call first -> reference bits for replay comparison. */
    CHECK(fdit_color_match_apply_f32(d_src, d_dst, nullptr, W, H, &ss, &rs, &cfg, stream) == 0, "graph direct rc");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph direct sync");
    std::vector<float> direct(npx * 3);
    CHECK(cudaMemcpy(direct.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "graph direct readback");

    /* Poison dst before capture AND before every replay. */
    const std::vector<uint32_t> poison(npx * 3, 0x7FC00001u);
    CHECK(cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess, "poison pre-capture");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
    const int rc_cap = fdit_color_match_apply_f32(d_src, d_dst, nullptr, W, H, &ss, &rs, &cfg, stream);
    CHECK(rc_cap == 0 && cudaGetLastError() == cudaSuccess, "apply during capture -> 0");
    CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr, "end capture");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec != nullptr, "instantiate graph exec");

    bool rep_ok = true;
    std::vector<float> out1, out2;
    if (exec != nullptr) {
        for (int rep = 0; rep < 2 && rep_ok; ++rep) {
            if (cudaMemcpy(d_dst, poison.data(), npx * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) { rep_ok = false; break; }
            if (cudaGraphLaunch(exec, stream) != cudaSuccess) { rep_ok = false; break; }
            if (cudaStreamSynchronize(stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) { rep_ok = false; break; }
            std::vector<float> out(npx * 3);
            if (cudaMemcpy(out.data(), d_dst, npx * 3 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { rep_ok = false; break; }
            if (rep == 0) out1 = out; else out2 = out;
        }
    }
    CHECK(rep_ok && out1.size() == npx * 3 && out2.size() == npx * 3, "graph replay x2 clean");
    if (rep_ok && out1.size() == npx * 3 && out2.size() == npx * 3) {
        CHECK(bits_eq(out1.data(), out2.data(), npx * 3), "replay determinism bit-exact");
        CHECK(bits_eq(out1.data(), direct.data(), npx * 3), "replay == direct call bits");
        bool no_poison = true;
        for (size_t i = 0; i < npx * 3; ++i) {
            uint32_t ob;
            std::memcpy(&ob, &out1[i], 4);
            if (ob == 0x7FC00001u) no_poison = false;
        }
        CHECK(no_poison, "no stale qNaN poison after replay (kernel wrote every pixel)");
    }

    if (exec != nullptr) cudaGraphExecDestroy(exec);
    if (graph != nullptr) cudaGraphDestroy(graph);
    cudaFree(d_src); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* g) 26 MP CUDA-event bench + 3-cycle VRAM leak check                 */
/* ------------------------------------------------------------------ */

static void test_big_bench(cudaStream_t stream) {
    const int W = 6240;
    const int H = 4160;                    /* ~26 MP */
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
    CHECK(d_rgb && d_mask && d_dst, "big alloc (~830MB)");
    if (!d_rgb || !d_mask || !d_dst) {
        if (d_rgb) { cudaFree(d_rgb); }
        if (d_mask) { cudaFree(d_mask); }
        if (d_dst) { cudaFree(d_dst); }
        return;
    }
    CHECK(cudaMemcpy(d_rgb, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "big H2D rgb");
    CHECK(cudaMemcpy(d_mask, mask.data(), npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "big H2D mask");

    FditColorMatchStats ss, rs;
    std::memset(&ss, 0, sizeof(ss));
    std::memset(&rs, 0, sizeof(rs));
    FditColorMatchConfig cfg; fdit_color_match_default_config(&cfg);

    /* Warm up once before timing/leak asserts (allocates scratch). */
    CHECK(fdit_color_match_measure_f32(d_rgb, d_mask, W, H, 0, 0, &ss, stream) == 0, "warmup measure");
    rs = ss;
    rs.mean_L += 0.05f;
    rs.std_L *= 1.5f;
    rs.std_a *= 1.5f;
    rs.std_b *= 1.5f;
    CHECK(fdit_color_match_apply_f32(d_rgb, d_dst, d_mask, W, H, &ss, &rs, &cfg, stream) == 0, "warmup apply");
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "warmup sync");

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK(cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess, "event create");

    float ms_measure = -1.0f;
    float ms_apply = -1.0f;

    CHECK(cudaEventRecord(ev0, stream) == cudaSuccess, "record m0");
    const int rm = fdit_color_match_measure_f32(d_rgb, d_mask, W, H, 0, 0, &ss, stream);
    CHECK(cudaEventRecord(ev1, stream) == cudaSuccess, "record m1");
    CHECK(cudaEventSynchronize(ev1) == cudaSuccess && rm == 0, "bench measure rc");
    CHECK(cudaEventElapsedTime(&ms_measure, ev0, ev1) == cudaSuccess, "bench measure elapsed");

    CHECK(cudaEventRecord(ev0, stream) == cudaSuccess, "record a0");
    const int ra = fdit_color_match_apply_f32(d_rgb, d_dst, d_mask, W, H, &ss, &rs, &cfg, stream);
    CHECK(cudaEventRecord(ev1, stream) == cudaSuccess, "record a1");
    CHECK(cudaEventSynchronize(ev1) == cudaSuccess && ra == 0, "bench apply rc");
    CHECK(cudaEventElapsedTime(&ms_apply, ev0, ev1) == cudaSuccess, "bench apply elapsed");

    std::printf("[bench] 26MP measure %.3f ms / apply %.3f ms\n", ms_measure, ms_apply);
    CHECK(ms_measure < 2.5f, "26MP measure < 2.5 ms");
    CHECK(ms_apply < 3.0f, "26MP apply < 3.0 ms");

    /* 3 repeated cycles: free-VRAM delta must be exactly 0 each cycle. */
    bool leak_ok = true;
    for (int c = 0; c < 3 && leak_ok; ++c) {
        size_t free_b = 0;
        size_t total = 0;
        if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) { leak_ok = false; break; }
        if (fdit_color_match_measure_f32(d_rgb, d_mask, W, H, 0, 0, &ss, stream) != 0) { leak_ok = false; break; }
        if (fdit_color_match_apply_f32(d_rgb, d_dst, d_mask, W, H, &ss, &rs, &cfg, stream) != 0) { leak_ok = false; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { leak_ok = false; break; }
        size_t free_a = 0;
        if (cudaMemGetInfo(&free_a, &total) != cudaSuccess) { leak_ok = false; break; }
        if (free_a != free_b) leak_ok = false;
    }
    CHECK(leak_ok, "3-cycle cudaMemGetInfo delta == 0 (no VRAM leak)");

    if (ev0 != nullptr) cudaEventDestroy(ev0);
    if (ev1 != nullptr) cudaEventDestroy(ev1);
    cudaFree(d_rgb); cudaFree(d_mask); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* main                                                                 */
/* ------------------------------------------------------------------ */

int main() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("FAIL: cudaStreamCreate\n");
        return 1;
    }
    test_layout_defaults();
    test_errors(stream);
    test_small(stream);
    test_apply_parity(stream);
    test_transfer(stream);
    test_graph(stream);
    test_big_bench(stream);
    cudaStreamDestroy(stream);
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

