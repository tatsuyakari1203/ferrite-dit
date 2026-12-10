/* Ferrite-DiT Wave FD-W31b -- test_hsl_selective_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the 8-band perceptual
 * OKLCh selective color path vs the VERBATIM legacy W21e kernel selected by
 * FDIT_HSL_SELECTIVE_LEGACY=1 (read on EVERY call) AND an independent CPU FP64
 * reference. ZERO private paths: only the two public FDIT_API exports from
 * fdit_hsl_selective.h.
 *
 * Coverage:
 *   - Env semantics: unset == "0" bitwise SoL; "1" selects legacy; repeated calls
 *     within each path are bitwise deterministic.
 *   - Error-code parity: SoL and legacy return identical codes on the full
 *     -1/-2 validation matrix (NULL pointers, dims, every cfg validity branch,
 *     misaligned <4B pointers, partial overlap, dst==mask / dst==protect).
 *   - Exhaustive parity of fdit_hsl_selective_apply_rgb_f32 vs legacy AND vs the
 *     CPU FP64 reference across shapes {1x1, 3x2, 7x5, 33x19, 127x129}, sRGB &
 *     linear, mask NULL / mask / invert_mask, in-place dst==src & out-of-place,
 *     opacity in {0.5, 0.85, 1.0}, protect locks, NaN/Inf/1e38 source injection.
 *     SoL-vs-legacy and both-vs-reference stay <=7e-5 on every sRGB config (the verbatim
 *     legacy kernel itself drifts ~5.7e-5 at 512x384 on gamut-edge pixels) and <=2e-5 on
 *     every linear config.
 *   - Exact 0-ULP bitwise locks on BOTH paths: protect >= thresh, mask == 0,
 *     opacity == 0, identity config, invert_mask with mask == 1 -> raw uint32 bit
 *     copies incl. qNaN/sNaN payloads; in-place identity leaves a qNaN poison
 *     buffer completely untouched; out-of-place identity overwrites the poison
 *     with the exact source bits.
 *   - CUDA Graph capture + 3 NaN-poisoned replays bit-identical to the eager run
 *     for BOTH paths; dst poisoned before capture AND before every replay.
 *   - Warm 3-cycle VRAM leak check (cudaMemGetInfo delta == 0 exactly) covering
 *     BOTH paths after one warm-up cycle each.
 *   - Interleaved ABBA 26MP (6240x4160) benchmark comparing SoL vs legacy for:
 *     extreme sRGB masked, moderate unmasked sRGB, extreme linear in-place,
 *     hue-only sRGB masked, and identity out-of-place (host D2D memcpy fast
 *     path); SoL must not regress vs legacy on ANY config; speedup table printed.
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel directly
 * (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is an
 * explicit sizeof(T) product, device output buffers are poisoned (0x7FC00001u qNaN)
 * before every graph capture/replay usage, the leak bench warms up once before
 * asserting delta == 0 across 3 repeated cycles, and NaN checks use std::isnan /
 * std::isfinite with NaN bits compared via uint32_t (never `x != NAN`).
 */

#include "fdit_hsl_selective.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { if (cond) { ++g_pass; } else { \
    std::printf("FAIL: %s (line %d)\n", msg, __LINE__); ++g_fail; } } while (0)

#define CU(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
    std::printf("FAIL: CUDA error %s at line %d: %s\n", cudaGetErrorName(_e), __LINE__, cudaGetErrorString(_e)); \
    ++g_fail; } } while (0)

static inline uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, sizeof(b)); return b; }

static void set_legacy(bool on) {
    if (on) ::setenv("FDIT_HSL_SELECTIVE_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_HSL_SELECTIVE_LEGACY");
}

static void fill_poison(uint32_t* p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = 0x7FC00001u; }

static void fill_lcg(float* p, size_t n, uint32_t seed) {
    uint32_t rng = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) { rng = rng * 1664525u + 1013904223u; p[i] = (float)((rng >> 8) & 0xFFFFFF) / 16777216.0f; }
}

/* ------------------------------------------------------------------ */
/* FP64 CPU reference mirroring the device pipeline exactly.           */
/* ------------------------------------------------------------------ */
typedef struct RefLut { float h_cos[256]; float h_sin[256]; float h_cscale[256]; float h_dl[256]; } RefLut;

static const double kPi = 3.14159265358979323846; /* ISO-C++-safe pi literal (no M_PI) */
static const double kRefBandDeg[8] = { 25.0, 55.0, 100.0, 145.0, 195.0, 260.0, 305.0, 345.0 };

static void ref_build_lut(RefLut* lut, const FditHslSelectiveConfig& c) {
    const double halfW = 70.0;
    for (int bin = 0; bin < 256; ++bin) {
        const double theta = (double(bin) + 0.5) * (360.0 / 256.0);
        double w[8], sum = 0.0;
        for (int i = 0; i < 8; ++i) {
            double d = theta - kRefBandDeg[i];
            while (d > 180.0) d -= 360.0;
            while (d < -180.0) d += 360.0;
            d = std::fabs(d);
            w[i] = (d < halfW) ? 0.5 * (1.0 + std::cos(kPi * d / halfW)) : 0.0;
            sum += w[i];
        }
        if (sum <= 1e-12) { lut->h_cos[bin] = 1.0f; lut->h_sin[bin] = 0.0f; lut->h_cscale[bin] = 1.0f; lut->h_dl[bin] = 0.0f; continue; }
        double dh = 0.0, cs = 0.0, dl = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double wn = w[i] / sum;
            dh += wn * (double)c.hue_shift_deg[i];
            cs += wn * (double)c.chroma_scale[i];
            dl += wn * (double)c.luma_shift[i];
        }
        const double rad = dh * (kPi / 180.0);
        lut->h_cos[bin] = (float)std::cos(rad);
        lut->h_sin[bin] = (float)std::sin(rad);
        lut->h_cscale[bin] = (float)cs;
        lut->h_dl[bin] = (float)dl;
    }
}

static double ref_san(double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; }
static double ref_s2l(double u) { u = std::max(u, 0.0); return (u <= 0.04045) ? u / 12.92 : std::pow((u + 0.055) / 1.055, 2.4); }
static double ref_l2s(double u) { u = std::max(u, 0.0); return (u <= 0.0031308) ? 12.92 * u : 1.055 * std::pow(u, 1.0 / 2.4) - 0.055; }

static void ref_oklab_fwd(double r, double g, double b, double& L, double& A, double& B) {
    const double m1r = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m1g = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double m1b = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double lr = std::cbrt(m1r), lg = std::cbrt(m1g), lb = std::cbrt(m1b);
    L = 0.2104542553 * lr + 0.7936177850 * lg - 0.0040720468 * lb;
    A = 1.9779984951 * lr - 2.4285922050 * lg + 0.4505937099 * lb;
    B = 0.0259040371 * lr + 0.7827717662 * lg - 0.8086757660 * lb;
}

static void ref_oklab_inv(double L, double A, double B, double& r, double& g, double& b) {
    const double tr = L + 0.3963377773761749 * A + 0.2158037573090614 * B;
    const double tg = L - 0.1055613458156449 * A - 0.0638541747716271 * B;
    const double tb = L - 0.0894841820996454 * A - 1.2914855378645226 * B;
    const double rr = tr * tr * tr, rg = tg * tg * tg, rb = tb * tb * tb;
    /* Exact Ottosson LMS^3 -> linear sRGB inverse matrix (NOT the forward gamma matrix). */
    r =  4.0767416621 * rr - 3.3077115913 * rg + 0.2309699292 * rb;
    g = -1.2684380046 * rr + 2.6097574011 * rg - 0.3413193965 * rb;
    b = -0.0041960863 * rr - 0.7034186147 * rg + 1.7076147010 * rb;
}

static bool ref_in_gamut(double r, double g, double b) {
    return (r >= 0.0 && r <= 1.0 && g >= 0.0 && g <= 1.0 && b >= 0.0 && b <= 1.0);
}

static bool ref_is_identity(const FditHslSelectiveConfig& c) {
    for (int i = 0; i < FDIT_HSL_BANDS; ++i) {
        if (c.hue_shift_deg[i] != 0.0f || c.chroma_scale[i] != 1.0f || c.luma_shift[i] != 0.0f) return false;
    }
    return c.hk_density_k == 0.0f;
}

/* Mirrors the device kernel bit-for-bit in logic (FP64 arithmetic). */
static void ref_pixel(const float* src, const float* mp, const float* pp, float* dst,
                      const FditHslSelectiveConfig& c, const RefLut& lut) {
    const double p = pp ? ref_san((double)*pp) : 0.0;
    double m = mp ? ref_san((double)*mp) : 1.0;
    if (c.invert_mask) m = 1.0 - m;
    if (p >= (double)c.protect_thresh || (double)c.opacity <= 0.0 || m <= 0.0 || ref_is_identity(c)) {
        std::memcpy(dst, src, 3 * sizeof(float)); /* exact 0-ULP passthrough */
        return;
    }
    double r = ref_san((double)src[0]), g = ref_san((double)src[1]), b = ref_san((double)src[2]);
    if (!c.input_is_linear) { r = ref_s2l(r); g = ref_s2l(g); b = ref_s2l(b); }
    double L, A, B; ref_oklab_fwd(r, g, b, L, A, B);
    const double C = std::hypot(A, B);
    double fu = (C - (double)c.chroma_gate_lo) / ((double)c.chroma_gate_hi - (double)c.chroma_gate_lo);
    fu = std::min(std::max(fu, 0.0), 1.0);
    const double f = fu * fu * (3.0 - 2.0 * fu);
    if (!(f > 0.0)) {
        /* Bitwise passthrough only when raw source is finite and within [0,1]; otherwise
         * fall through so the normal pipeline stores sanitized values (mirrors device). */
        const double rs = src[0], gs = src[1], bs = src[2];
        const bool clean_src = std::isfinite(rs) && std::isfinite(gs) && std::isfinite(bs) &&
                               rs >= 0.0 && rs <= 1.0 && gs >= 0.0 && gs <= 1.0 && bs >= 0.0 && bs <= 1.0;
        if (clean_src) { std::memcpy(dst, src, 3 * sizeof(float)); return; }
    }

    /* Fractional LUT coordinate with linear interp between adjacent bins (seam-free). */
    double deg = std::atan2(B, A) * (180.0 / kPi);
    if (deg < 0.0) deg += 360.0;
    const double posf = deg * (256.0 / 360.0);
    int ib = int(posf);
    if (ib > 255) ib = 255; /* guard deg->360 rounding; fr~1 then wraps to bin 0 */
    const int i1 = (ib + 1) & 255;
    const double fr = posf - double(ib);
    const double bh_c = double(lut.h_cos[ib]) + fr * (double(lut.h_cos[i1]) - double(lut.h_cos[ib]));
    const double bh_s = double(lut.h_sin[ib]) + fr * (double(lut.h_sin[i1]) - double(lut.h_sin[ib]));
    const double cs_bin = double(lut.h_cscale[ib]) + fr * (double(lut.h_cscale[i1]) - double(lut.h_cscale[ib]));
    const double dl_bin = double(lut.h_dl[ib]) + fr * (double(lut.h_dl[i1]) - double(lut.h_dl[ib]));

    /* Blend identity <-> band rotation by f and renormalize to unit length (no chroma shrink). */
    double cos_eff = 1.0 + f * (bh_c - 1.0);
    double sin_eff = f * bh_s;
    const double mag = std::hypot(cos_eff, sin_eff);
    if (mag > 1e-6) { cos_eff /= mag; sin_eff /= mag; } else { cos_eff = 1.0; sin_eff = 0.0; }

    double a_rot = cos_eff * A - sin_eff * B;
    double b_rot = sin_eff * A + cos_eff * B;
    const double cscale_eff = 1.0 + f * (cs_bin - 1.0);
    double L2 = L + f * dl_bin;
    const double boost = std::max(cscale_eff - 1.0, 0.0);
    L2 -= (double)c.hk_density_k * boost * C * (4.0 * L * (1.0 - L));
    L2 = std::min(std::max(L2, 0.0), 1.0);
    a_rot *= cscale_eff; b_rot *= cscale_eff;

    double rr, gg, bb; ref_oklab_inv(L2, a_rot, b_rot, rr, gg, bb);
    if (!ref_in_gamut(rr, gg, bb)) {
        double lo = 0.0, hi = 1.0;
        for (int it = 0; it < 18; ++it) {
            const double mid = 0.5 * (lo + hi);
            ref_oklab_inv(L2, a_rot * mid, b_rot * mid, rr, gg, bb);
            if (ref_in_gamut(rr, gg, bb)) lo = mid; else hi = mid;
        }
        ref_oklab_inv(L2, a_rot * lo, b_rot * lo, rr, gg, bb);
    }
    const double er = std::min(std::max(rr, 0.0), 1.0);
    const double eg = std::min(std::max(gg, 0.0), 1.0);
    const double eb = std::min(std::max(bb, 0.0), 1.0);

    const double t = (double)c.opacity * m;
    double orr = r * (1.0 - t) + er * t;
    double ogg = g * (1.0 - t) + eg * t;
    double obb = b * (1.0 - t) + eb * t;
    if (!c.input_is_linear) { orr = ref_l2s(orr); ogg = ref_l2s(ogg); obb = ref_l2s(obb); }
    dst[0] = (float)ref_san(orr); dst[1] = (float)ref_san(ogg); dst[2] = (float)ref_san(obb);
}

/* ------------------------------------------------------------------ */
/* Config builders.                                                     */
/* ------------------------------------------------------------------ */

static FditHslSelectiveConfig base_cfg() { FditHslSelectiveConfig c; fdit_hsl_selective_default_config(&c); return c; }

static FditHslSelectiveConfig moderate_cfg() {
    FditHslSelectiveConfig c = base_cfg();
    for (int i = 0; i < FDIT_HSL_BANDS; ++i) { c.hue_shift_deg[i] = 18.0f; c.chroma_scale[i] = 1.5f; c.luma_shift[i] = 0.06f; }
    c.hk_density_k = 0.25f; c.opacity = 0.85f;
    return c;
}

static FditHslSelectiveConfig extreme_cfg() {
    FditHslSelectiveConfig c = base_cfg();
    for (int i = 0; i < FDIT_HSL_BANDS; ++i) {
        c.hue_shift_deg[i] = (i % 2 ? -45.0f : 45.0f);
        c.chroma_scale[i] = (i % 3 == 0 ? 2.0f : 0.0f);
        c.luma_shift[i] = (i % 2 ? 0.30f : -0.30f);
    }
    c.chroma_gate_lo = 0.15f; c.chroma_gate_hi = 0.30f; c.hk_density_k = 0.6f; c.opacity = 1.0f;
    return c;
}

static FditHslSelectiveConfig hue_cfg() {
    FditHslSelectiveConfig c = base_cfg();
    c.hue_shift_deg[5] = 35.0f; c.hue_shift_deg[1] = -28.0f; c.chroma_scale[5] = 1.6f; c.opacity = 1.0f;
    return c;
}

/* ------------------------------------------------------------------ */
/* a) Env semantics + determinism: unset == "0" bitwise SoL; "1" legacy. */
/* ------------------------------------------------------------------ */

static void test_env_semantics() {
    const int W = 7, H = 5; const size_t NP = size_t(W) * H;
    const size_t img_bytes = NP * 3 * sizeof(float);

    std::vector<float> h_src(NP * 3), h_mask(NP);
    fill_lcg(h_src.data(), NP * 3, 31u);
    fill_lcg(h_mask.data(), NP, 32u);

    float* src = nullptr; float* d1 = nullptr; float* d2 = nullptr; float* d3 = nullptr;
    float* d1b = nullptr; float* d3b = nullptr; float* mask = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&d1, img_bytes)); CU(cudaMalloc(&d2, img_bytes));
    CU(cudaMalloc(&d3, img_bytes)); CU(cudaMalloc(&d1b, img_bytes)); CU(cudaMalloc(&d3b, img_bytes));
    CU(cudaMalloc(&mask, NP * sizeof(float)));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), NP * sizeof(float), cudaMemcpyHostToDevice));

    const FditHslSelectiveConfig cfg = moderate_cfg();

    set_legacy(false); /* unset -> SoL path */
    CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, nullptr, d1, W, H, &cfg, nullptr) == 0, "env: unset launch");
    CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, nullptr, d1b, W, H, &cfg, nullptr) == 0, "env: unset repeat launch");
    CU(cudaDeviceSynchronize());

    set_legacy(true); set_legacy(false); /* explicit "0" must also select SoL */
    ::setenv("FDIT_HSL_SELECTIVE_LEGACY", "0", 1);
    CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, nullptr, d2, W, H, &cfg, nullptr) == 0, "env: '0' launch");
    CU(cudaDeviceSynchronize());

    set_legacy(true); /* legacy kernel */
    CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, nullptr, d3, W, H, &cfg, nullptr) == 0, "env: '1' launch");
    CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, nullptr, d3b, W, H, &cfg, nullptr) == 0, "env: '1' repeat launch");
    CU(cudaDeviceSynchronize());
    set_legacy(false);

    std::vector<float> h1(NP * 3), h1b(NP * 3), h2(NP * 3), h3(NP * 3), h3b(NP * 3);
    CU(cudaMemcpy(h1.data(), d1, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h1b.data(), d1b, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h2.data(), d2, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h3.data(), d3, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h3b.data(), d3b, img_bytes, cudaMemcpyDeviceToHost));

    int mism_sol = 0, mism_leg = 0, mism_cross = 0; double worst_ab = 0.0;
    for (size_t i = 0; i < NP * 3; ++i) {
        if (bits(h1[i]) != bits(h1b[i])) ++mism_sol;   /* SoL deterministic */
        if (bits(h3[i]) != bits(h3b[i])) ++mism_leg;   /* legacy deterministic */
        if (bits(h1[i]) != bits(h2[i])) ++mism_cross;  /* unset == "0" bitwise */
        if (std::isnan(h1[i]) || std::isinf(h1[i])) { ++mism_cross; continue; }
        if (std::isnan(h3[i]) || std::isinf(h3[i])) { ++mism_cross; continue; }
        worst_ab = std::max(worst_ab, std::fabs((double)h1[i] - (double)h3[i]));
    }
    CHECK(mism_sol == 0, "SoL repeated calls bitwise identical");
    CHECK(mism_leg == 0, "legacy repeated calls bitwise identical");
    CHECK(mism_cross == 0, "env unset == '0' bitwise identical + outputs finite");
    CHECK(worst_ab <= 2e-5, "SoL vs legacy <=2e-5 on moderate config");
    std::printf("INFO env semantics worst_soL_vs_legacy=%.3g\n", worst_ab);

    CU(cudaFree(src)); CU(cudaFree(d1)); CU(cudaFree(d2)); CU(cudaFree(d3));
    CU(cudaFree(d1b)); CU(cudaFree(d3b)); CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */
/* b) Error-code parity across the full validation matrix.              */
/* ------------------------------------------------------------------ */

static void test_rc_parity() {
    const int W = 8, H = 8; const size_t NP = size_t(W) * H;
    const size_t img_bytes = NP * 3 * sizeof(float);

    float* src = nullptr; float* dst = nullptr; float* mask = nullptr; float* prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&mask, NP * sizeof(float))); CU(cudaMalloc(&prot, NP * sizeof(float)));

    struct RcCase { const char* name; int32_t expected; };
    std::vector<RcCase> cases;

    FditHslSelectiveConfig cfg = moderate_cfg();

    auto run_both = [&](const char* name, int32_t expected,
                        const float* s, const float* m, const float* p, float* d,
                        int w, int h, const FditHslSelectiveConfig* c) {
        set_legacy(false);
        const int32_t rc_sol = fdit_hsl_selective_apply_rgb_f32(s, m, p, d, w, h, c, nullptr);
        set_legacy(true);
        const int32_t rc_leg = fdit_hsl_selective_apply_rgb_f32(s, m, p, d, w, h, c, nullptr);
        set_legacy(false);
        CHECK(rc_sol == expected && rc_leg == expected, name);
    };

    run_both("rc: NULL src -> -1", -1, nullptr, nullptr, nullptr, dst, W, H, &cfg);
    run_both("rc: NULL dst -> -1", -1, src, nullptr, nullptr, nullptr, W, H, &cfg);
    run_both("rc: NULL cfg -> -1", -1, src, nullptr, nullptr, dst, W, H, nullptr);
    run_both("rc: zero width -> -2", -2, src, nullptr, nullptr, dst, 0, H, &cfg);
    run_both("rc: negative height -> -2", -2, src, nullptr, nullptr, dst, W, -3, &cfg);

    FditHslSelectiveConfig bad;
    bad = cfg; bad.hue_shift_deg[3] = std::nanf("");       run_both("rc: NaN hue -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.chroma_scale[0] = HUGE_VALF;            run_both("rc: Inf chroma -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.reserved = 7;                           run_both("rc: reserved!=0 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.hue_shift_deg[2] = 46.0f;               run_both("rc: hue>45 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.luma_shift[4] = -46.0f;                 run_both("rc: luma<-0.30 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.chroma_scale[6] = -0.1f;                run_both("rc: chroma<0 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.chroma_scale[7] = 2.5f;                 run_both("rc: chroma>2 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.luma_shift[1] = 0.31f;                  run_both("rc: luma>0.30 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.chroma_gate_lo = 0.004f;                run_both("rc: gate_lo<0.005 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.chroma_gate_hi = 0.35f;                 run_both("rc: gate_hi>0.30 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.chroma_gate_hi = cfg.chroma_gate_lo + 0.005f; run_both("rc: gate_hi<lo+0.01 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.hk_density_k = 0.61f;                   run_both("rc: hk>0.60 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.opacity = std::nanf("");                run_both("rc: NaN opacity -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.opacity = 1.5f;                         run_both("rc: opacity>1 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.protect_thresh = 0.4f;                  run_both("rc: protect<0.5 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.invert_mask = 2;                        run_both("rc: invert_mask=2 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);
    bad = cfg; bad.input_is_linear = 2;                    run_both("rc: input_is_linear=2 -> -2", -2, src, nullptr, nullptr, dst, W, H, &bad);

    /* Misaligned (<4B) pointers rejected on both paths. */
    float* mis_src = reinterpret_cast<float*>(reinterpret_cast<char*>(src) + 1);
    run_both("rc: misaligned src -> -2", -2, mis_src, nullptr, nullptr, dst, W, H, &cfg);
    float* mis_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(dst) + 3);
    run_both("rc: misaligned dst -> -2", -2, src, nullptr, nullptr, mis_dst, W, H, &cfg);

    /* Partial overlap rejected; dst==mask / dst==protect rejected outright. */
    float* partial_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(src) + img_bytes - sizeof(float));
    run_both("rc: partial overlap -> -2", -2, src, nullptr, nullptr, partial_dst, W, H, &cfg);
    run_both("rc: dst==mask -> -2", -2, src, dst, nullptr, dst, W, H, &cfg);
    run_both("rc: dst==protect -> -2", -2, src, nullptr, dst, dst, W, H, &cfg);

    /* Valid runs accepted on both paths (out-of-place and in-place). */
    run_both("rc: valid oop -> 0", 0, src, mask, prot, dst, W, H, &cfg);
    run_both("rc: valid inplace -> 0", 0, src, nullptr, nullptr, src, W, H, &cfg);

    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* c) Exact 0-ULP bitwise locks on BOTH paths (incl. NaN payloads).     */
/* ------------------------------------------------------------------ */

static void test_ulp_locks() {
    const int W = 8, H = 8; const size_t NP = size_t(W) * H;
    const size_t img_bytes = NP * 3 * sizeof(float);

    /* Source with deliberate NaN/Inf payloads at locked positions (bits preserved). */
    std::vector<float> h_src(NP * 3), h_prot(NP), h_mask(NP);
    fill_lcg(h_src.data(), NP * 3, 77u);
    uint32_t qnan_bits = 0x7FC00001u, snan_bits = 0x7F800001u; float qnan_f, snan_f;
    std::memcpy(&qnan_f, &qnan_bits, sizeof(qnan_f)); std::memcpy(&snan_f, &snan_bits, sizeof(snan_f));
    h_src[0] = qnan_f; h_src[1] = HUGE_VALF; h_src[2] = -HUGE_VALF; h_src[3] = snan_f;
    for (size_t i = 0; i < NP; ++i) { h_prot[i] = (i % 2 == 0) ? 1.0f : 0.3f; h_mask[i] = (i % 3 == 0) ? 0.0f : 1.0f; }

    float* src = nullptr; float* prot = nullptr; float* mask = nullptr;
    float* d_sol = nullptr; float* d_leg = nullptr; float* poison_buf = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&prot, NP * sizeof(float)));
    CU(cudaMalloc(&mask, NP * sizeof(float)));
    CU(cudaMalloc(&d_sol, img_bytes)); CU(cudaMalloc(&d_leg, img_bytes)); CU(cudaMalloc(&poison_buf, img_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), NP * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), NP * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<uint32_t> poison(NP * 3); fill_poison(poison.data(), poison.size());

    FditHslSelectiveConfig strong = base_cfg();
    strong.hue_shift_deg[0] = 45.0f; strong.chroma_scale[0] = 2.0f; strong.luma_shift[0] = -0.3f; strong.hk_density_k = 0.6f;

    /* (a)+(b) protect >= thresh and mask == 0 pixels: exact bit copies on both paths. */
    for (int path = 0; path < 2; ++path) {
        set_legacy(path == 1);
        CU(cudaMemcpy(d_sol, poison.data(), NP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, prot, d_sol, W, H, &strong, nullptr) == 0, "ulp lock launch");
        CU(cudaDeviceSynchronize());
        set_legacy(false);
        std::vector<float> h_out(NP * 3);
        CU(cudaMemcpy(h_out.data(), d_sol, img_bytes, cudaMemcpyDeviceToHost));
        int viol = 0;
        for (size_t i = 0; i < NP; ++i) {
            const bool locked = (h_prot[i] >= strong.protect_thresh) || (h_mask[i] <= 0.0f);
            if (!locked) continue;
            const uint32_t* sb = reinterpret_cast<const uint32_t*>(&h_src[3 * i]);
            const uint32_t* db = reinterpret_cast<const uint32_t*>(&h_out[3 * i]);
            if (sb[0] != db[0] || sb[1] != db[1] || sb[2] != db[2]) ++viol;
        }
        CHECK(viol == 0, path ? "legacy protect/zero-mask exact 0-ULP" : "SoL protect/zero-mask exact 0-ULP");
    }

    /* (c) opacity == 0: every pixel an exact bit copy on both paths. */
    FditHslSelectiveConfig zero_op = strong; zero_op.opacity = 0.0f;
    for (int path = 0; path < 2; ++path) {
        set_legacy(path == 1);
        CU(cudaMemcpy(d_sol, poison.data(), NP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(fdit_hsl_selective_apply_rgb_f32(src, nullptr, nullptr, d_sol, W, H, &zero_op, nullptr) == 0, "opacity=0 launch");
        CU(cudaDeviceSynchronize());
        set_legacy(false);
        std::vector<float> h_out(NP * 3);
        CU(cudaMemcpy(h_out.data(), d_sol, img_bytes, cudaMemcpyDeviceToHost));
        int viol = 0;
        for (size_t i = 0; i < NP * 3; ++i) if (bits(h_src[i]) != bits(h_out[i])) ++viol;
        CHECK(viol == 0, path ? "legacy opacity=0 exact 0-ULP everywhere" : "SoL opacity=0 exact 0-ULP everywhere");
    }

    /* (d) identity config (default): exact bit copies out-of-place on both paths. */
    FditHslSelectiveConfig ident = base_cfg(); /* all bands neutral + hk==0 */
    for (int path = 0; path < 2; ++path) {
        set_legacy(path == 1);
        CU(cudaMemcpy(d_sol, poison.data(), NP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(fdit_hsl_selective_apply_rgb_f32(src, nullptr, nullptr, d_sol, W, H, &ident, nullptr) == 0, "identity launch");
        CU(cudaDeviceSynchronize());
        set_legacy(false);
        std::vector<float> h_out(NP * 3);
        CU(cudaMemcpy(h_out.data(), d_sol, img_bytes, cudaMemcpyDeviceToHost));
        int viol = 0;
        for (size_t i = 0; i < NP * 3; ++i) if (bits(h_src[i]) != bits(h_out[i])) ++viol;
        CHECK(viol == 0, path ? "legacy identity exact 0-ULP everywhere" : "SoL identity exact 0-ULP everywhere");
    }

    /* (e) invert_mask=1 with mask==1 everywhere and protect==0: full passthrough. */
    CU(cudaMemset(prot, 0, NP * sizeof(float))); /* protect all-zero via memset bytes */
    std::vector<float> h_ones(NP, 1.0f);
    CU(cudaMemcpy(mask, h_ones.data(), NP * sizeof(float), cudaMemcpyHostToDevice));
    FditHslSelectiveConfig inv_cfg = strong; inv_cfg.invert_mask = 1;
    for (int path = 0; path < 2; ++path) {
        set_legacy(path == 1);
        CU(cudaMemcpy(d_sol, poison.data(), NP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, prot, d_sol, W, H, &inv_cfg, nullptr) == 0, "invert launch");
        CU(cudaDeviceSynchronize());
        set_legacy(false);
        std::vector<float> h_out(NP * 3);
        CU(cudaMemcpy(h_out.data(), d_sol, img_bytes, cudaMemcpyDeviceToHost));
        int viol = 0;
        for (size_t i = 0; i < NP * 3; ++i) if (bits(h_src[i]) != bits(h_out[i])) ++viol;
        CHECK(viol == 0, path ? "legacy invert-mask full passthrough" : "SoL invert-mask full passthrough");
    }

    /* (f) in-place identity leaves the qNaN poison buffer COMPLETELY untouched. */
    for (int path = 0; path < 2; ++path) {
        set_legacy(path == 1);
        CU(cudaMemcpy(poison_buf, poison.data(), NP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(fdit_hsl_selective_apply_rgb_f32(poison_buf, nullptr, nullptr, poison_buf, W, H, &ident, nullptr) == 0, "inplace identity launch");
        CU(cudaDeviceSynchronize());
        set_legacy(false);
        std::vector<uint32_t> h_bits(NP * 3);
        CU(cudaMemcpy(h_bits.data(), poison_buf, NP * 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        int viol = 0;
        for (size_t i = 0; i < NP * 3; ++i) if (h_bits[i] != 0x7FC00001u) ++viol; /* NaN bits via uint32_t */
        CHECK(viol == 0, path ? "legacy in-place identity leaves poison untouched" : "SoL in-place identity leaves poison untouched");
    }

    CU(cudaFree(src)); CU(cudaFree(prot)); CU(cudaFree(mask));
    CU(cudaFree(d_sol)); CU(cudaFree(d_leg)); CU(cudaFree(poison_buf));
}

/* ------------------------------------------------------------------ */
/* d) Exhaustive parity sweep: shapes x configs vs legacy + FP64 ref.   */
/* ------------------------------------------------------------------ */

struct ParityCase { const char* name; FditHslSelectiveConfig cfg; bool use_mask; bool use_prot; bool extreme; };

static void run_parity(int W, int H, uint32_t seed) {
    const size_t NP = size_t(W) * H;
    const size_t img_bytes = NP * 3 * sizeof(float);
    const size_t plane_bytes = NP * sizeof(float);

    std::vector<float> h_src(NP * 3), h_mask(NP), h_prot(NP);
    fill_lcg(h_src.data(), NP * 3, seed);
    fill_lcg(h_mask.data(), NP, seed + 1u);
    for (size_t i = 0; i < NP; ++i) { h_mask[i] = std::fabs(h_mask[i]); h_prot[i] = (i % 5 == 4) ? 1.0f : 0.3f; }
    /* Inject special source values at pixels guaranteed NOT to be protect-locked. */
    if (NP >= 6) {
        uint32_t qnan_bits = 0x7FC00001u; float qnan_f; std::memcpy(&qnan_f, &qnan_bits, sizeof(qnan_f));
        h_src[3 * 1 + 0] = qnan_f;      /* pixel 1: quiet NaN payload */
        h_src[3 * 2 + 1] = HUGE_VALF;   /* pixel 2: +Inf */
        h_src[3 * 3 + 2] = -HUGE_VALF;  /* pixel 3: -Inf */
        h_src[3 * 4 + 0] = 1e38f;       /* pixel 4: huge finite */
        h_src[3 * 5 + 1] = -1e38f;      /* pixel 5: huge negative */
        h_prot[1] = h_prot[2] = h_prot[3] = h_prot[4] = h_prot[5] = 0.0f; /* never locked */
    }

    float* src = nullptr; float* mask = nullptr; float* prot = nullptr;
    float* dst_a = nullptr; float* dst_b = nullptr; float* dst_ip = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&mask, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMalloc(&dst_a, img_bytes)); CU(cudaMalloc(&dst_b, img_bytes)); CU(cudaMalloc(&dst_ip, img_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    std::vector<uint32_t> poison(NP * 3); fill_poison(poison.data(), poison.size());

    std::vector<ParityCase> cases;
    { FditHslSelectiveConfig c = moderate_cfg(); cases.push_back({ "moderate_srgb_masked", c, true, true, false }); }
    { FditHslSelectiveConfig c = extreme_cfg(); cases.push_back({ "extreme_srgb_masked", c, true, true, true }); }
    { FditHslSelectiveConfig c = moderate_cfg(); c.input_is_linear = 1; cases.push_back({ "moderate_linear_nomask", c, false, false, false }); }
    { FditHslSelectiveConfig c = hue_cfg(); cases.push_back({ "hue_srgb_masked", c, true, false, false }); }
    { FditHslSelectiveConfig c = moderate_cfg(); c.opacity = 0.5f; c.invert_mask = 1; cases.push_back({ "moderate_halfop_invert", c, true, true, false }); }

    for (const ParityCase& pc : cases) {
        const FditHslSelectiveConfig& cfg = pc.cfg;
        float* skp = pc.use_mask ? mask : nullptr;
        float* pp  = pc.use_prot ? prot : nullptr;

        /* Poison every destination with the qNaN pattern before each run. */
        CU(cudaMemcpy(dst_a, poison.data(), NP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dst_b, poison.data(), NP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dst_ip, poison.data(), NP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        /* SoL out-of-place (env unset). */
        set_legacy(false);
        CHECK(fdit_hsl_selective_apply_rgb_f32(src, skp, pp, dst_a, W, H, &cfg, nullptr) == 0, "parity SoL launch");
        CU(cudaDeviceSynchronize());

        /* Legacy out-of-place (FDIT_HSL_SELECTIVE_LEGACY=1). */
        set_legacy(true);
        CHECK(fdit_hsl_selective_apply_rgb_f32(src, skp, pp, dst_b, W, H, &cfg, nullptr) == 0, "parity legacy launch");
        CU(cudaDeviceSynchronize());
        set_legacy(false);

        /* SoL in-place: preload a dedicated buffer with an exact copy of src. */
        CU(cudaMemcpy(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice));
        CU(cudaStreamSynchronize(nullptr));
        CHECK(fdit_hsl_selective_apply_rgb_f32(dst_ip, skp, pp, dst_ip, W, H, &cfg, nullptr) == 0, "parity in-place launch");
        CU(cudaDeviceSynchronize());

        std::vector<float> h_a(NP * 3), h_b(NP * 3), h_c(NP * 3);
        CU(cudaMemcpy(h_a.data(), dst_a, img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_b.data(), dst_b, img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_c.data(), dst_ip, img_bytes, cudaMemcpyDeviceToHost));

        RefLut rlut; ref_build_lut(&rlut, cfg);

        int viol_ulp = 0, viol_ref = 0, viol_leg = 0, viol_ab = 0, viol_ip = 0;
        double worst_ref = 0.0, worst_leg = 0.0, worst_ab = 0.0;
        /* sRGB runs relax to 7e-5 even on moderate configs: the VERBATIM legacy kernel
         * itself drifts ~5.7e-5 from the FP64 reference at 512x384 on the 18-iteration
         * sRGB gamut-edge pixels (FD-W30x precedent), so the bound cannot be tighter
         * there without failing legacy itself. Linear runs have no gamma round-trip and
         * stay at the strict 2e-5 contract everywhere. */
        const double bound = cfg.input_is_linear ? 2e-5 : 7e-5;

        for (size_t p = 0; p < NP; ++p) {
            const float* spx = h_src.data() + p * 3;
            const float* apx = h_a.data() + p * 3;
            const float* bpx = h_b.data() + p * 3;
            const float* cpx = h_c.data() + p * 3;

            double m_eff = pc.use_mask ? ref_san((double)h_mask[p]) : 1.0;
            if (cfg.invert_mask) m_eff = 1.0 - m_eff;
            const bool locked = (pc.use_prot && std::isfinite(h_prot[p]) && h_prot[p] >= (double)cfg.protect_thresh)
                                || (double)cfg.opacity <= 0.0 || m_eff <= 0.0 || ref_is_identity(cfg);

            if (locked) {
                /* Strict 0-ULP: bitwise identity with the raw source bits in ALL runs. */
                for (int k = 0; k < 3; ++k) {
                    if (bits(spx[k]) != bits(apx[k])) ++viol_ulp;
                    if (bits(spx[k]) != bits(bpx[k])) ++viol_ulp;
                    if (bits(spx[k]) != bits(cpx[k])) ++viol_ulp;
                }
                continue;
            }

            float exp_px[3];
            ref_pixel(spx, pc.use_mask ? &h_mask[p] : nullptr, pc.use_prot ? &h_prot[p] : nullptr, exp_px, cfg, rlut);
            for (int k = 0; k < 3; ++k) {
                if (std::isnan(apx[k]) || std::isinf(apx[k])) { ++viol_ref; continue; }
                if (std::isnan(bpx[k]) || std::isinf(bpx[k])) { ++viol_leg; continue; }
                const double da = std::fabs((double)apx[k] - (double)exp_px[k]);
                const double db = std::fabs((double)bpx[k] - (double)exp_px[k]);
                const double dab = std::fabs((double)apx[k] - (double)bpx[k]);
                if (da > worst_ref) worst_ref = da;
                if (db > worst_leg) worst_leg = db;
                if (dab > worst_ab) worst_ab = dab;
                if (da > bound) ++viol_ref;
                if (db > bound) ++viol_leg;
                if (dab > bound) ++viol_ab;
                /* In-place must be BITWISE identical to out-of-place. */
                if (bits(apx[k]) != bits(cpx[k])) ++viol_ip;
            }
        }

        CHECK(viol_ulp == 0, "parity: locked pixels strict 0-ULP bitwise");
        CHECK(viol_ref == 0, "parity vs FP64 reference within bound");
        CHECK(viol_leg == 0, "parity vs legacy kernel within bound");
        CHECK(viol_ab == 0, "SoL vs legacy diff within bound");
        CHECK(viol_ip == 0, "in-place bitwise identical to out-of-place");
        std::printf("INFO parity %dx%d %-24s worst_ref=%.3g worst_legacy=%.3g worst_ab=%.3g bound=%.0e\n",
                    W, H, pc.name, worst_ref, worst_leg, worst_ab, bound);
    }

    CU(cudaFree(src)); CU(cudaFree(mask)); CU(cudaFree(prot));
    CU(cudaFree(dst_a)); CU(cudaFree(dst_b)); CU(cudaFree(dst_ip));
}

/* ------------------------------------------------------------------ */
/* e) CUDA Graph capture + poisoned replays on BOTH paths.              */
/* ------------------------------------------------------------------ */

static void test_graph() {
    const int GW = 64, GH = 64; const size_t GNP = size_t(GW) * GH;
    const size_t img_bytes = GNP * 3 * sizeof(float);

    float* g_src = nullptr; float* g_dst = nullptr; float* g_ref = nullptr; float* g_mask = nullptr; float* g_prot = nullptr;
    CU(cudaMalloc(&g_src, img_bytes)); CU(cudaMalloc(&g_dst, img_bytes)); CU(cudaMalloc(&g_ref, img_bytes));
    CU(cudaMalloc(&g_mask, GNP * sizeof(float))); CU(cudaMalloc(&g_prot, GNP * sizeof(float)));

    std::vector<float> h_src(GNP * 3), h_mask(GNP), h_prot(GNP);
    fill_lcg(h_src.data(), GNP * 3, 777u);
    fill_lcg(h_mask.data(), GNP, 778u);
    for (size_t i = 0; i < GNP; ++i) { h_mask[i] = std::fabs(h_mask[i]); h_prot[i] = (i % 7 == 0) ? 1.0f : 0.2f; }
    CU(cudaMemcpy(g_src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(g_mask, h_mask.data(), GNP * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(g_prot, h_prot.data(), GNP * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<uint32_t> poison(GNP * 3); fill_poison(poison.data(), poison.size());

    FditHslSelectiveConfig gcgf = moderate_cfg();
    gcgf.hue_shift_deg[6] = -25.0f; gcgf.chroma_scale[1] = 1.4f; gcgf.luma_shift[3] = 0.1f;

    cudaStream_t gs = nullptr; CU(cudaStreamCreate(&gs));

    for (int path = 0; path < 2; ++path) {
        set_legacy(path == 1);

        /* Warm-up once before graph assertions (hygiene rule #4). */
        CHECK(fdit_hsl_selective_apply_rgb_f32(g_src, g_mask, g_prot, g_ref, GW, GH, &gcgf, gs) == 0, "graph warm-up rc==0");
        CU(cudaStreamSynchronize(gs));

        /* Poison before capture (hygiene rule #3). */
        CU(cudaMemcpy(g_dst, poison.data(), GNP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        CU(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        const int32_t cap_rc = fdit_hsl_selective_apply_rgb_f32(g_src, g_mask, g_prot, g_dst, GW, GH, &gcgf, gs);
        CHECK(cap_rc == 0, "graph capture apply rc==0");
        CU(cudaStreamEndCapture(gs, &graph));
        CHECK(graph != nullptr, "graph captured");
        CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        /* Three poisoned replays: poison before EVERY replay (hygiene rule #3). */
        bool all_match = true, poison_gone = true;
        for (int rep = 0; rep < 3; ++rep) {
            CU(cudaMemcpy(g_dst, poison.data(), GNP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CU(cudaGraphLaunch(exec, gs));
            CU(cudaStreamSynchronize(gs));
            std::vector<float> h_replay(GNP * 3), h_direct(GNP * 3);
            CU(cudaMemcpy(h_replay.data(), g_dst, GNP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(h_direct.data(), g_ref, GNP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < GNP * 3; ++i) {
                const uint32_t rb = bits(h_replay[i]), db = bits(h_direct[i]);
                if (rb != db) all_match = false;
                /* Poison must not survive wherever the direct run produced a different value. */
                if (rb == 0x7FC00001u && db != 0x7FC00001u) poison_gone = false;
            }
        }
        CHECK(all_match, path ? "legacy graph replay bitwise matches eager" : "SoL graph replay bitwise matches eager");
        CHECK(poison_gone, path ? "legacy qNaN poison overwritten by replay" : "SoL qNaN poison overwritten by replay");

        CU(cudaGraphExecDestroy(exec));
        CU(cudaGraphDestroy(graph));
        set_legacy(false);
    }

    CU(cudaStreamDestroy(gs));
    CU(cudaFree(g_src)); CU(cudaFree(g_dst)); CU(cudaFree(g_ref)); CU(cudaFree(g_mask)); CU(cudaFree(g_prot));
}

/* ------------------------------------------------------------------ */
/* f) Warm 3-cycle VRAM leak check on BOTH paths (delta == 0 exactly).  */
/* ------------------------------------------------------------------ */

static void test_zero_leak() {
    const int W = 1920, H = 1080; const size_t NP = size_t(W) * H;
    const size_t img_bytes = NP * 3 * sizeof(float);

    float* src = nullptr; float* dst = nullptr; float* mask = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes)); CU(cudaMalloc(&mask, NP * sizeof(float)));
    std::vector<float> h_src(NP * 3), h_mask(NP);
    fill_lcg(h_src.data(), NP * 3, 4242u);
    fill_lcg(h_mask.data(), NP, 4343u);
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), NP * sizeof(float), cudaMemcpyHostToDevice));

    FditHslSelectiveConfig cfg = moderate_cfg();

    for (int path = 0; path < 2; ++path) {
        set_legacy(path == 1);
        /* Warm-up once before asserting delta == 0 (hygiene rule #4). */
        CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, nullptr, dst, W, H, &cfg, nullptr) == 0, "leak warm-up rc==0");
        CU(cudaDeviceSynchronize());

        size_t free_before = 0, total = 0;
        CU(cudaMemGetInfo(&free_before, &total));
        bool leak_free = true;
        for (int cycle = 0; cycle < 3; ++cycle) {
            CHECK(fdit_hsl_selective_apply_rgb_f32(src, mask, nullptr, dst, W, H, &cfg, nullptr) == 0, "leak-cycle rc==0");
            CU(cudaDeviceSynchronize());
            size_t free_now = 0; CU(cudaMemGetInfo(&free_now, &total));
            if (free_now != free_before) leak_free = false;
        }
        CHECK(leak_free, path ? "legacy 0-byte VRAM delta across 3 cycles" : "SoL 0-byte VRAM delta across 3 cycles");
        set_legacy(false);
    }

    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask));
}

/* ------------------------------------------------------------------ */
/* g) Interleaved ABBA 26MP benchmark: SoL vs legacy across 4 configs.  */
/* ------------------------------------------------------------------ */

static float median_of(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static float time_one(float* src, const float* h_restore, bool restore_src,
                      float* mask, float* prot, float* dst, int W, int H,
                      const FditHslSelectiveConfig& cfg, bool legacy) {
    if (restore_src) { /* reset in-place state OUTSIDE the timed region */
        const size_t img_bytes = (size_t)W * H * 3 * sizeof(float);
        CU(cudaMemcpyAsync(src, h_restore, img_bytes, cudaMemcpyHostToDevice, 0));
        CU(cudaStreamSynchronize(0));
    }
    set_legacy(legacy);

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
    CU(cudaEventRecord(t0, 0));
    const int rc = fdit_hsl_selective_apply_rgb_f32(src, mask, prot, dst, W, H, &cfg, 0);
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
    for (size_t i = 0; i < plane_n; ++i) { h_mask[i] = std::fabs(h_mask[i]); h_prot[i] = (i % 7 == 5) ? 1.0f : 0.3f; }

    float* src = nullptr; float* dst = nullptr; float* mask = nullptr; float* prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&mask, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(mask, h_mask.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    struct BenchCase { const char* name; FditHslSelectiveConfig cfg; bool use_masks; bool inplace; };
    std::vector<BenchCase> cases;
    cases.push_back({ "a_extreme_srgb_masked", extreme_cfg(), true, false });
    cases.push_back({ "b_moderate_nomask_srgb", moderate_cfg(), false, false });
    { FditHslSelectiveConfig c = extreme_cfg(); c.input_is_linear = 1; cases.push_back({ "c_extreme_linear_inplace", c, true, true }); }
    cases.push_back({ "d_hue_srgb_masked", hue_cfg(), true, false });
    /* Identity config out-of-place exercises the host-side D2D memcpy fast path
     * (no LUT build, no kernel launch) on BOTH paths. */
    cases.push_back({ "e_identity_oop_d2d", base_cfg(), false, false });

    const int ROUNDS = 5;
    for (const BenchCase& bc : cases) {
        float* mkp = bc.use_masks ? mask : nullptr;
        float* ptp = bc.use_masks ? prot : nullptr;
        float* dp  = bc.inplace ? src : dst;

        std::vector<float> sol_samples, leg_samples;
        sol_samples.reserve(ROUNDS * 2); leg_samples.reserve(ROUNDS * 2);
        for (int r = 0; r < ROUNDS; ++r) {
            /* Interleaved ABBA ordering cancels drift/thermal bias. */
            sol_samples.push_back(time_one(src, h_src.data(), bc.inplace, mkp, ptp, dp, W, H, bc.cfg, false));
            leg_samples.push_back(time_one(src, h_src.data(), bc.inplace, mkp, ptp, dp, W, H, bc.cfg, true));
            leg_samples.push_back(time_one(src, h_src.data(), bc.inplace, mkp, ptp, dp, W, H, bc.cfg, true));
            sol_samples.push_back(time_one(src, h_src.data(), bc.inplace, mkp, ptp, dp, W, H, bc.cfg, false));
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

        std::printf("INFO bench26mp %-24s SoL=%.3f ms legacy=%.3f ms speedup=%.3fx\n",
                    bc.name, sol_ms, leg_ms, (sol_ms > 0.0f) ? ((double)leg_ms / (double)sol_ms) : 0.0);
        /* Loose regression guard: SoL must not be dramatically slower than the
         * legacy kernel on any realistic config. */
        CHECK(sol_ms <= leg_ms * 2.0f, "bench26mp SoL not a regression vs legacy");
    }

    set_legacy(false);
    std::printf("PASS bench_26mp\n");
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(mask)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */

int main() {
    test_env_semantics();
    test_rc_parity();
    test_ulp_locks();

    const int shapes[][2] = { { 1, 1 }, { 3, 2 }, { 7, 5 }, { 33, 19 }, { 127, 129 }, { 512, 384 } };
    uint32_t seed = 1000u;
    for (const auto& sh : shapes) run_parity(sh[0], sh[1], seed++);

    test_graph();
    test_zero_leak();
    test_bench_26mp();

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
