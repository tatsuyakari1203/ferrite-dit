/* Ferrite-DiT Wave FD-W31k — standalone C++17 Speed-of-Light test for fdit_dodge_burn.
 *
 * Coverage:
 *  - Parity vs legacy kernel (tol <= 1e-4) AND vs an independent FP64 CPU reference across
 *    sRGB/linear x OOP/in-place x masked/protect/null-masks/sparse-15%/neutral-strengths/opacity==0/
 *    out-of-gamut high-chroma stress.
 *  - Hostile NaN/Inf/+-3e38 inputs on src & masks: finite [0,1] on active px, exact 0-ULP raw NaN bit
 *    preservation on passthrough px (uint32 bit compare), exact SoL vs legacy parity.
 *  - Dynamic FDIT_DODGE_BURN_LEGACY=0/1/unset/"2"/"" toggle + full -1/-2 error-code parity across paths.
 *  - CUDA Graph capture + qNaN-poisoned replay x5 (OOP + in-place + D2D zero-effect, SoL + legacy).
 *  - 0 B VRAM leak check x3 (SoL + legacy) after one warm-up cycle.
 *  - 26MP (6240x4160) honest ABBA benchmark: dense sRGB OOP, dense linear IP, sparse 15% portrait IP
 *    (mask-first bypass!), sparse 15% OOP, and opacity==0 D2D fast path.
 *
 * CUDA test hygiene: host vectors are ONLY ever moved via cudaMalloc + cudaMemcpy(H2D/D2H); every byte count
 * is multiplied by sizeof(T); device outputs are qNaN-poisoned before capture & before every replay; one warm-up
 * precedes every cudaMemGetInfo delta==0 assertion; std::isnan/std::isfinite are used (never x != NAN) and NaN
 * patterns are compared via uint32_t raw bits.
 */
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

/* Host vectors ONLY ever reach the device through cudaMemcpy with an explicit sizeof-multiplied byte count. */
static void upload(float* dev, const std::vector<float>& h) {
    CHECK_CUDA(cudaMemcpy(dev, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
}

static void download_bits(const DevBuf& b, std::vector<uint32_t>& out) {
    out.assign(b.bytes / sizeof(uint32_t), 0u);
    CHECK_CUDA(cudaMemcpy(out.data(), b.p, b.bytes, cudaMemcpyDeviceToHost)); /* bytes already sizeof-scaled */
}

/* qNaN poison pattern uploaded via H2D memcpy (never host data() into a kernel). */
static void poison_qnan(DevBuf& b) {
    std::vector<uint32_t> pat(b.bytes / sizeof(uint32_t), 0x7FC00001u);
    CHECK_CUDA(cudaMemcpy(b.p, pat.data(), pat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

/* ---- deterministic LCG fill in [lo, hi] ---- */
static void fill_lcg(float* out, size_t n, float lo, float hi, uint32_t seed) {
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        out[i] = lo + (hi - lo) * (static_cast<double>(s >> 8) / 16777216.0);
    }
}

/* ---- dynamic legacy toggle: mode 0 = unset, 1 = "1", 2 = "0", 3 = "true", 4 = "2", 5 = "" ---- */
static void set_legacy_env(int mode) {
    switch (mode) {
        case 0: unsetenv("FDIT_DODGE_BURN_LEGACY"); break;
        case 1: setenv("FDIT_DODGE_BURN_LEGACY", "1", 1); break;
        case 2: setenv("FDIT_DODGE_BURN_LEGACY", "0", 1); break;
        case 3: setenv("FDIT_DODGE_BURN_LEGACY", "true", 1); break;
        case 4: setenv("FDIT_DODGE_BURN_LEGACY", "2", 1); break;
        case 5: setenv("FDIT_DODGE_BURN_LEGACY", "", 1); break;
    }
}

/* Raw-bit reinterpretation helper: uint32_t -> float via memcpy (NEVER static_cast, which converts the integer value). */
static inline float fdit_bits_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/* ------------------------------------------------------------------ */
/* Independent FP64 CPU reference mirroring the device pipeline exactly. */
/* ------------------------------------------------------------------ */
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

static float ref_san_mask(float v) { return std::isfinite(v) ? std::min(std::max(v, 0.0f), 1.0f) : 0.0f; }

/* Host-side mirror of the device passthrough predicate (neutral strengths OR protect OR opacity OR both masks). */
static bool ref_is_passthrough(const FditDodgeBurnConfig& c, float dm_raw, float bm_raw, float pm_raw) {
    const double dm = static_cast<double>(ref_san_mask(dm_raw));
    const double bm = static_cast<double>(ref_san_mask(bm_raw));
    const double pm = static_cast<double>(ref_san_mask(pm_raw));
    return (c.dodge_strength <= 0.0f && c.burn_strength <= 0.0f && c.burn_chroma_boost <= 0.0f && c.dodge_chroma_taper <= 0.0f) ||
           pm >= c.protect_thresh || c.opacity <= 0.0f || (dm <= 0.0 && bm <= 0.0);
}

/* Mirrors the device kernel exactly (FP64 arithmetic on sanitized inputs). */
static void ref_apply_pixel(const float* src, const float* dm_p, const float* bm_p, const float* pm_p,
                            float* dst, const FditDodgeBurnConfig& c) {
    const double dm = static_cast<double>(ref_san_mask(dm_p ? dm_p[0] : 0.0f));
    const double bm = static_cast<double>(ref_san_mask(bm_p ? bm_p[0] : 0.0f));
    const double pm = pm_p ? static_cast<double>(ref_san_mask(pm_p[0])) : 0.0;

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

    pr = L0 + (pr - L0) * c.opacity;
    pg = G0 + (pg - G0) * c.opacity;
    pb = B0 + (pb - B0) * c.opacity;

    if (!c.input_is_linear) { pr = ref_lin_to_srgb(pr); pg = ref_lin_to_srgb(pg); pb = ref_lin_to_srgb(pb); }
    auto fin = [](double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; };
    dst[0] = static_cast<float>(fin(pr));
    dst[1] = static_cast<float>(fin(pg));
    dst[2] = static_cast<float>(fin(pb));
}

/* ------------------------------------------------------------------ */
/* Parity harness: legacy vs SoL vs FP64 reference over one scenario.   */
/* ------------------------------------------------------------------ */
struct MaskSet {
    std::vector<float> dm, bm, pm; // empty vector => NULL mask pointer on device
};

static void run_parity_case(const char* name, int W, int H, const FditDodgeBurnConfig& cfg,
                            const std::vector<float>& src_h, const MaskSet& masks, bool check_in_place) {
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3u * sizeof(float);

    DevBuf src(rgb_bytes), dstL(rgb_bytes), dstS(rgb_bytes), dstS0(rgb_bytes), dstT(rgb_bytes), ipbuf(rgb_bytes);

    upload(src.p, src_h);
    float* dm_p = nullptr; float* bm_p = nullptr; float* pm_p = nullptr;
    DevBuf dm_buf(masks.dm.empty() ? 4 : masks.dm.size() * sizeof(float));
    DevBuf bm_buf(masks.bm.empty() ? 4 : masks.bm.size() * sizeof(float));
    DevBuf pm_buf(masks.pm.empty() ? 4 : masks.pm.size() * sizeof(float));
    if (!masks.dm.empty()) { upload(dm_buf.p, masks.dm); dm_p = dm_buf.p; }
    if (!masks.bm.empty()) { upload(bm_buf.p, masks.bm); bm_p = bm_buf.p; }
    if (!masks.pm.empty()) { upload(pm_buf.p, masks.pm); pm_p = pm_buf.p; }

    /* Legacy path: FDIT_DODGE_BURN_LEGACY == "1" verbatim kernel. */
    set_legacy_env(1);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm_p, bm_p, pm_p, dstL.p, W, H, &cfg, nullptr) == 0, name);
    CHECK_CUDA(cudaDeviceSynchronize());

    /* SoL path: unset env. */
    set_legacy_env(0);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm_p, bm_p, pm_p, dstS.p, W, H, &cfg, nullptr) == 0, name);
    CHECK_CUDA(cudaDeviceSynchronize());

    /* SoL path with explicit "0" and "true" env values must be bit-identical to unset (any value != "1"). */
    set_legacy_env(2);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm_p, bm_p, pm_p, dstS0.p, W, H, &cfg, nullptr) == 0, name);
    set_legacy_env(3);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm_p, bm_p, pm_p, dstT.p, W, H, &cfg, nullptr) == 0, name);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> bitsL, bitsS, bitsS0, bitsT;
    download_bits(dstL, bitsL); download_bits(dstS, bitsS);
    download_bits(dstS0, bitsS0); download_bits(dstT, bitsT);

    const uint32_t* src_bits = reinterpret_cast<const uint32_t*>(src_h.data());

    size_t n_pass = 0, n_active = 0;
    for (size_t px = 0; px < npix; ++px) {
        const float dm_raw = masks.dm.empty() ? 0.0f : masks.dm[px];
        const float bm_raw = masks.bm.empty() ? 0.0f : masks.bm[px];
        const float pm_raw = masks.pm.empty() ? 0.0f : masks.pm[px];
        const bool pt = ref_is_passthrough(cfg, dm_raw, bm_raw, pm_raw);

        if (pt) {
            ++n_pass;
            /* Exact 0-ULP raw-bit passthrough on BOTH paths, including NaN bit preservation (uint32 compare). */
            EXPECT(bitsS[3 * px + 0] == bitsL[3 * px + 0] && bitsS[3 * px + 1] == bitsL[3 * px + 1] &&
                   bitsS[3 * px + 2] == bitsL[3 * px + 2], name);
            EXPECT(bitsS[3 * px + 0] == src_bits[3 * px + 0] && bitsS[3 * px + 1] == src_bits[3 * px + 1] &&
                   bitsS[3 * px + 2] == src_bits[3 * px + 2], name);
            continue;
        }
        ++n_active;

        /* SoL vs legacy parity within the 1e-4 budget. */
        for (int ch = 0; ch < 3; ++ch) {
            const float vl = fdit_bits_f32(bitsL[3 * px + ch]);
            const float vs = fdit_bits_f32(bitsS[3 * px + ch]);
            EXPECT(!std::isnan(vs) && std::isfinite(vs) && vs >= 0.0f && vs <= 1.0f, name); /* active px finite [0,1] */
            EXPECT(std::fabs(vs - vl) <= 1e-4f, name);
        }

        /* Independent FP64 reference parity (MUFU approximations budgeted at 2e-4). */
        float ref_px[3];
        ref_apply_pixel(&src_h[3 * px], masks.dm.empty() ? nullptr : &masks.dm[px],
                        masks.bm.empty() ? nullptr : &masks.bm[px],
                        masks.pm.empty() ? nullptr : &masks.pm[px], ref_px, cfg);
        for (int ch = 0; ch < 3; ++ch) {
            EXPECT(std::fabs(fdit_bits_f32(bitsS[3 * px + ch]) - ref_px[ch]) <= 2e-4f, name);
        }
    }

    /* "0" / "true" env variants must be bit-identical to the unset SoL run. */
    EXPECT(bitsS0 == bitsS && bitsT == bitsS, name);

    /* In-place SoL: dst == src on a dedicated buffer; must match the OOP result within tol (bit-exact on passthrough). */
    if (check_in_place) {
        CHECK_CUDA(cudaMemcpy(ipbuf.p, src.p, rgb_bytes, cudaMemcpyDeviceToDevice));
        set_legacy_env(0);
        EXPECT(fdit_dodge_burn_apply_rgb_f32(ipbuf.p, dm_p, bm_p, pm_p, ipbuf.p, W, H, &cfg, nullptr) == 0, name);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint32_t> bitsIP;
        download_bits(ipbuf, bitsIP);
        for (size_t px = 0; px < npix; ++px) {
            const float dm_raw = masks.dm.empty() ? 0.0f : masks.dm[px];
            const float bm_raw = masks.bm.empty() ? 0.0f : masks.bm[px];
            const float pm_raw = masks.pm.empty() ? 0.0f : masks.pm[px];
            if (ref_is_passthrough(cfg, dm_raw, bm_raw, pm_raw)) {
                EXPECT(bitsIP[3 * px + 0] == bitsS[3 * px + 0] && bitsIP[3 * px + 1] == bitsS[3 * px + 1] &&
                       bitsIP[3 * px + 2] == bitsS[3 * px + 2], name);
            } else {
                for (int ch = 0; ch < 3; ++ch) {
                    EXPECT(std::fabs(fdit_bits_f32(bitsIP[3 * px + ch]) - fdit_bits_f32(bitsS[3 * px + ch])) <= 1e-4f, name);
                }
            }
        }
    }

    std::printf("PASS parity %-28s (%zu px: %zu passthrough / %zu active)\n", name, npix, n_pass, n_active);
}

static void test_parity_matrix() {
    const int W = 96, H = 64;
    const size_t npix = (size_t)W * H;

    std::vector<float> src_h(npix * 3u);
    fill_lcg(src_h.data(), src_h.size(), 0.0f, 1.0f, 12345u);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);

    /* Dense varying masks (sRGB OOP + in-place). */
    MaskSet dense;
    dense.dm.resize(npix); dense.bm.resize(npix);
    fill_lcg(dense.dm.data(), npix, 0.0f, 1.0f, 777u);
    fill_lcg(dense.bm.data(), npix, 0.0f, 1.0f, 888u);
    run_parity_case("srgb_oop_dense", W, H, cfg, src_h, dense, true);

    /* Linear mode OOP + in-place. */
    FditDodgeBurnConfig cfg_lin = cfg; cfg_lin.input_is_linear = 1;
    run_parity_case("linear_oop_dense", W, H, cfg_lin, src_h, dense, true);

    /* Protect mask straddling the threshold (1.0 protected; NaN/Inf sanitized to unprotected). */
    MaskSet prot = dense;
    prot.pm.resize(npix);
    for (size_t i = 0; i < npix; ++i) {
        const uint32_t k = static_cast<uint32_t>(i) % 5u;
        prot.pm[i] = (k == 0u) ? 1.0f : (k == 1u) ? NAN : (k == 2u) ? INFINITY : (k == 3u) ? -INFINITY : 0.5f;
    }
    run_parity_case("protect_straddle", W, H, cfg, src_h, prot, true);

    /* NULL sculpt masks => global zero-effect fast path (SoL D2D vs legacy kernel passthrough). */
    MaskSet nullm;
    run_parity_case("null_masks_fastpath", W, H, cfg, src_h, nullm, true);

    /* Sparse ~15% elliptical portrait mask (exercises the mask-first early bypass). */
    MaskSet sparse;
    sparse.dm.resize(npix); sparse.bm.resize(npix);
    size_t cov = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double nx = (static_cast<double>(x) / static_cast<double>(W)) - 0.5;
            const double ny = (static_cast<double>(y) / static_cast<double>(H)) - 0.42;
            const bool inside = (nx * nx) / (0.19 * 0.19) + (ny * ny) / (0.26 * 0.26) <= 1.0;
            sparse.dm[(size_t)y * W + x] = inside ? 1.0f : 0.0f;
            sparse.bm[(size_t)y * W + x] = inside ? 0.7f : 0.0f;
            if (inside) ++cov;
        }
    }
    std::printf("INFO sparse coverage %.2f%%\n", 100.0 * static_cast<double>(cov) / static_cast<double>(npix));
    run_parity_case("sparse_15_portrait", W, H, cfg, src_h, sparse, true);

    /* Neutral strengths => global zero-effect fast path. */
    FditDodgeBurnConfig cfg_neutral = cfg;
    cfg_neutral.dodge_strength = 0.0f; cfg_neutral.burn_strength = 0.0f;
    cfg_neutral.burn_chroma_boost = 0.0f; cfg_neutral.dodge_chroma_taper = 0.0f;
    run_parity_case("neutral_strengths", W, H, cfg_neutral, src_h, dense, true);

    /* opacity == 0 => global zero-effect fast path. */
    FditDodgeBurnConfig cfg_op0 = cfg; cfg_op0.opacity = 0.0f;
    run_parity_case("opacity_zero", W, H, cfg_op0, src_h, dense, true);

    /* Out-of-gamut high-chroma stress: saturated primaries + maxed chroma knobs drive the bisection hard. */
    std::vector<float> hot_h(npix * 3u);
    for (size_t i = 0; i < npix; ++i) {
        const uint32_t k = static_cast<uint32_t>(i) % 6u;
        float r = 0.0f, g = 0.0f, b = 0.0f;
        switch (k) {
            case 0u: r = 1.0f; g = 0.0f; b = 0.0f; break;   // pure red
            case 1u: r = 0.0f; g = 1.0f; b = 0.0f; break;   // pure green
            case 2u: r = 0.0f; g = 0.0f; b = 1.0f; break;   // pure blue (concave gamut edge!)
            case 3u: r = 1.0f; g = 1.0f; b = 0.0f; break;   // yellow
            case 4u: r = 0.4f; g = 0.0f; b = 1.0f; break;   // violet
            default: r = 1.0f; g = 0.2f; b = 0.9f; break;   // magenta-ish
        }
        hot_h[3 * i + 0] = r; hot_h[3 * i + 1] = g; hot_h[3 * i + 2] = b;
    }
    FditDodgeBurnConfig cfg_hot = cfg;
    cfg_hot.dodge_strength = 0.5f; cfg_hot.burn_strength = 0.5f;
    cfg_hot.burn_chroma_boost = 0.5f; cfg_hot.dodge_chroma_taper = 0.6f;
    MaskSet hot_masks;
    hot_masks.dm.resize(npix); hot_masks.bm.resize(npix);
    fill_lcg(hot_masks.dm.data(), npix, 0.3f, 1.0f, 4242u);
    fill_lcg(hot_masks.bm.data(), npix, 0.3f, 1.0f, 5252u);
    run_parity_case("out_of_gamut_stress", W, H, cfg_hot, hot_h, hot_masks, true);

    set_legacy_env(0); // leave the environment clean for later tests
}

/* ------------------------------------------------------------------ */
/* Hostile NaN/Inf/+-3e38 inputs on src & masks.                        */
/* ------------------------------------------------------------------ */
static void test_hostile_inputs() {
    const int W = 96, H = 64;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3u * sizeof(float);

    std::vector<float> src_h(npix * 3u), dm_h(npix), bm_h(npix), pm_h(npix);
    const float hostile[] = { NAN, INFINITY, -INFINITY, 3e38f, -3e38f, 1e-40f, 0.0f, 1.0f, -1.0f, 2.5f };
    for (size_t i = 0; i < npix * 3u; ++i) src_h[i] = hostile[(i + (i / 7u)) % 10u];
    for (size_t i = 0; i < npix; ++i) {
        dm_h[i] = hostile[(i + 1u) % 10u];
        bm_h[i] = hostile[(i + 3u) % 10u];
        pm_h[i] = ((i % 5u) == 0u) ? 1.0f : hostile[(i + 5u) % 10u]; /* every 5th px protected */
    }

    DevBuf src(rgb_bytes), dstL(rgb_bytes), dstS(rgb_bytes), ipbuf(rgb_bytes);
    DevBuf dm_buf(npix * sizeof(float)), bm_buf(npix * sizeof(float)), pm_buf(npix * sizeof(float));
    upload(src.p, src_h); upload(dm_buf.p, dm_h); upload(bm_buf.p, bm_h); upload(pm_buf.p, pm_h);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);

    set_legacy_env(1);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm_buf.p, bm_buf.p, pm_buf.p, dstL.p, W, H, &cfg, nullptr) == 0, "hostile legacy");
    set_legacy_env(0);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm_buf.p, bm_buf.p, pm_buf.p, dstS.p, W, H, &cfg, nullptr) == 0, "hostile sol");
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> bitsL, bitsS;
    download_bits(dstL, bitsL); download_bits(dstS, bitsS);
    std::vector<uint32_t> src_bits(npix * 3u);
    for (size_t i = 0; i < npix * 3u; ++i) std::memcpy(&src_bits[i], &src_h[i], sizeof(float)); /* raw-bit view of src */

    size_t n_pass = 0, n_active = 0;
    for (size_t px = 0; px < npix; ++px) {
        if (ref_is_passthrough(cfg, dm_h[px], bm_h[px], pm_h[px])) {
            ++n_pass;
            /* Exact raw-bit preservation incl. NaN bit patterns (uint32 compare, never x != NAN). */
            EXPECT(bitsS[3 * px + 0] == src_bits[3 * px + 0] && bitsS[3 * px + 1] == src_bits[3 * px + 1] &&
                   bitsS[3 * px + 2] == src_bits[3 * px + 2], "hostile passthrough bits");
            EXPECT(bitsL[3 * px + 0] == src_bits[3 * px + 0] && bitsL[3 * px + 1] == src_bits[3 * px + 1] &&
                   bitsL[3 * px + 2] == src_bits[3 * px + 2], "hostile legacy passthrough bits");
        } else {
            ++n_active;
            for (int ch = 0; ch < 3; ++ch) {
                const float vs = fdit_bits_f32(bitsS[3 * px + ch]);
                EXPECT(!std::isnan(vs) && std::isfinite(vs) && vs >= 0.0f && vs <= 1.0f, "hostile active finite [0,1]");
                EXPECT(std::fabs(vs - fdit_bits_f32(bitsL[3 * px + ch])) <= 1e-4f, "hostile SoL vs legacy parity");
            }
        }
    }

    /* In-place hostile run: same properties on the mutated buffer. */
    CHECK_CUDA(cudaMemcpy(ipbuf.p, src.p, rgb_bytes, cudaMemcpyDeviceToDevice));
    set_legacy_env(0);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(ipbuf.p, dm_buf.p, bm_buf.p, pm_buf.p, ipbuf.p, W, H, &cfg, nullptr) == 0, "hostile in-place");
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint32_t> bitsIP;
    download_bits(ipbuf, bitsIP);
    for (size_t px = 0; px < npix; ++px) {
        if (ref_is_passthrough(cfg, dm_h[px], bm_h[px], pm_h[px])) {
            EXPECT(bitsIP[3 * px + 0] == src_bits[3 * px + 0] && bitsIP[3 * px + 1] == src_bits[3 * px + 1] &&
                   bitsIP[3 * px + 2] == src_bits[3 * px + 2], "hostile in-place passthrough bits");
        } else {
            for (int ch = 0; ch < 3; ++ch) {
                const float vs = fdit_bits_f32(bitsIP[3 * px + ch]);
                EXPECT(!std::isnan(vs) && std::isfinite(vs) && vs >= 0.0f && vs <= 1.0f, "hostile IP finite [0,1]");
            }
        }
    }

    std::printf("PASS hostile_inputs (%zu passthrough / %zu active)\n", n_pass, n_active);
}

/* ------------------------------------------------------------------ */
/* Error-code parity across both paths + dynamic toggle proof.          */
/* ------------------------------------------------------------------ */
static void test_error_codes_and_toggle() {
    const int W = 32, H = 24;
    const size_t rgb_bytes = (size_t)W * H * 3 * sizeof(float);
    const size_t mask_bytes = (size_t)W * H * sizeof(float);

    DevBuf src(rgb_bytes), dst(rgb_bytes), dm(mask_bytes), bm(mask_bytes), odd(rgb_bytes + 8);
    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);

    std::vector<float> ones(mask_bytes / sizeof(float), 1.0f);
    upload(dm.p, ones); upload(bm.p, ones);

    auto run_matrix = [&](int env_mode) -> std::vector<int> {
        set_legacy_env(env_mode);
        std::vector<int> codes;
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(nullptr, nullptr, nullptr, nullptr, dst.p, W, H, &cfg, nullptr));
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, nullptr, W, H, &cfg, nullptr));
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, nullptr, nullptr));
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, 0, H, &cfg, nullptr));
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, -3, &cfg, nullptr));
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, INT32_MAX, INT32_MAX, &cfg, nullptr));
        FditDodgeBurnConfig bad; fdit_dodge_burn_default_config(&bad); bad.dodge_strength = NAN;
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr));
        fdit_dodge_burn_default_config(&bad); bad.burn_l_floor = 0.9f;
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr));
        fdit_dodge_burn_default_config(&bad); bad.reserved1 = 7;
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr));
        fdit_dodge_burn_default_config(&bad); bad.opacity = NAN;
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr));
        fdit_dodge_burn_default_config(&bad); bad.input_is_linear = 2;
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, dst.p, W, H, &bad, nullptr));
        float* odd_src = reinterpret_cast<float*>(reinterpret_cast<char*>(odd.p) + 1);
        float* odd_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(dst.p) + 1);
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(odd_src, nullptr, nullptr, nullptr, dst.p, W, H, &cfg, nullptr));
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, odd_dst, W, H, &cfg, nullptr));
        float* partial = reinterpret_cast<float*>(reinterpret_cast<char*>(src.p) + 4);
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, nullptr, nullptr, nullptr, partial, W, H, &cfg, nullptr));
        /* dst aliasing any mask rejected (dst placed INSIDE the dodge-mask buffer). */
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, nullptr, nullptr,
                                                      reinterpret_cast<float*>(reinterpret_cast<char*>(dm.p) + 4), W, H, &cfg, nullptr));
        /* valid call must succeed on both paths */
        codes.push_back(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst.p, W, H, &cfg, nullptr));
        return codes;
    };

    const std::vector<int> codes_legacy = run_matrix(1);
    const std::vector<int> codes_sol = run_matrix(0);
    EXPECT(codes_legacy == codes_sol && codes_legacy.size() == 16u && codes_sol.size() == 16u,
           "error-code parity legacy vs SoL");
    for (size_t i = 0; i < codes_sol.size(); ++i) {
        const int expected = (i < 3u) ? -1 : (i < 15u) ? -2 : 0; /* NULL -> -1; dims/cfg/align/overlap -> -2; valid -> 0 */
        EXPECT(codes_sol[i] == expected && codes_legacy[i] == expected, "expected error literal per code slot");
    }

    /* Dynamic toggle proof: same buffers, env flipped BETWEEN calls, no re-init anywhere. */
    const size_t npix = (size_t)W * H;
    std::vector<float> src_h(npix * 3u);
    fill_lcg(src_h.data(), src_h.size(), 0.1f, 1.5f, 999u);
    upload(src.p, src_h);

    DevBuf dA(rgb_bytes), dB(rgb_bytes), dC(rgb_bytes), dD(rgb_bytes);
    set_legacy_env(1);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dA.p, W, H, &cfg, nullptr) == 0, "toggle legacy");
    set_legacy_env(2); /* "0" -> SoL */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dB.p, W, H, &cfg, nullptr) == 0, "toggle zero");
    set_legacy_env(4); /* "2" -> SoL */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dC.p, W, H, &cfg, nullptr) == 0, "toggle two");
    set_legacy_env(5); /* "" -> SoL */
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dD.p, W, H, &cfg, nullptr) == 0, "toggle empty");
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> bitsA, bitsB, bitsC, bitsD;
    download_bits(dA, bitsA); download_bits(dB, bitsB); download_bits(dC, bitsC); download_bits(dD, bitsD);
    for (size_t i = 0; i < bitsB.size(); ++i) {
        EXPECT(std::fabs(fdit_bits_f32(bitsB[i]) - fdit_bits_f32(bitsA[i])) <= 1e-4f, "toggle parity");
        EXPECT(std::fabs(fdit_bits_f32(bitsC[i]) - fdit_bits_f32(bitsA[i])) <= 1e-4f, "toggle parity");
        EXPECT(std::fabs(fdit_bits_f32(bitsD[i]) - fdit_bits_f32(bitsA[i])) <= 1e-4f, "toggle parity");
    }

    /* Zero-effect D2D fast path vs legacy kernel passthrough must be bit-identical (and equal to raw src bits). */
    FditDodgeBurnConfig cfg_op0 = cfg; cfg_op0.opacity = 0.0f;
    DevBuf dZ1(rgb_bytes), dZ2(rgb_bytes);
    set_legacy_env(1);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dZ1.p, W, H, &cfg_op0, nullptr) == 0, "zero-effect legacy");
    set_legacy_env(0);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dZ2.p, W, H, &cfg_op0, nullptr) == 0, "zero-effect sol D2D");
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint32_t> bitsZ1, bitsZ2;
    download_bits(dZ1, bitsZ1); download_bits(dZ2, bitsZ2);
    std::vector<uint32_t> src_bits(npix * 3u);
    for (size_t i = 0; i < npix * 3u; ++i) std::memcpy(&src_bits[i], &src_h[i], sizeof(float)); /* raw-bit view of src */
    EXPECT(bitsZ1 == bitsZ2 && bitsZ2 == src_bits, "zero-effect bit parity vs raw src bits");

    /* In-place zero-effect fast path returns 0 and touches nothing. */
    DevBuf dIP(rgb_bytes);
    CHECK_CUDA(cudaMemcpy(dIP.p, src.p, rgb_bytes, cudaMemcpyDeviceToDevice));
    set_legacy_env(0);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(dIP.p, dm.p, bm.p, nullptr, dIP.p, W, H, &cfg_op0, nullptr) == 0, "zero-effect in-place");
    std::vector<uint32_t> bitsIP;
    download_bits(dIP, bitsIP);
    for (size_t i = 0; i < npix * 3u; ++i) EXPECT(bitsIP[i] == src_bits[i], "zero-effect in-place untouched bits");

    set_legacy_env(0);
    std::printf("PASS error_codes_and_toggle\n");
}

/* ------------------------------------------------------------------ */
/* CUDA Graph capture + qNaN-poisoned replay x5 (SoL + legacy).         */
/* ------------------------------------------------------------------ */
struct GraphCase {
    const char* name;
    bool in_place;      /* src == dst buffer */
    bool zero_effect;   /* opacity == 0 => D2D fast path on SoL */
};

static void run_graph_case(const GraphCase& gc, int env_mode) {
    const int W = 64, H = 48;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3u * sizeof(float);

    std::vector<float> src_h(npix * 3u);
    fill_lcg(src_h.data(), src_h.size(), 0.0f, 1.0f, 99u);
    std::vector<float> ones(npix, 1.0f);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);
    if (gc.zero_effect) cfg.opacity = 0.0f;

    DevBuf src(rgb_bytes), dst_direct(rgb_bytes), work(rgb_bytes);
    DevBuf dm_buf(npix * sizeof(float)), bm_buf(npix * sizeof(float));
    upload(src.p, src_h); upload(dm_buf.p, ones); upload(bm_buf.p, ones);

    set_legacy_env(env_mode);

    if (gc.in_place) {
        /* Warm up the selected path once before capture (hygiene rule 4). */
        CHECK_CUDA(cudaMemcpy(work.p, src.p, rgb_bytes, cudaMemcpyDeviceToDevice));
        EXPECT(fdit_dodge_burn_apply_rgb_f32(work.p, dm_buf.p, bm_buf.p, nullptr, work.p, W, H, &cfg, nullptr) == 0, gc.name);
        /* Direct-run reference from a pristine copy of the input state. */
        CHECK_CUDA(cudaMemcpy(work.p, src.p, rgb_bytes, cudaMemcpyDeviceToDevice));
        EXPECT(fdit_dodge_burn_apply_rgb_f32(work.p, dm_buf.p, bm_buf.p, nullptr, work.p, W, H, &cfg, nullptr) == 0, gc.name);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint32_t> bits_direct;
        download_bits(work, bits_direct);

        cudaStream_t stream;
        CHECK_CUDA(cudaStreamCreate(&stream));
        poison_qnan(work); /* poison before capture so any missed write is caught */
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        const int32_t rc = fdit_dodge_burn_apply_rgb_f32(work.p, dm_buf.p, bm_buf.p, nullptr, work.p, W, H, &cfg, stream);
        CHECK_CUDA(cudaGetLastError());
        cudaGraph_t graph;
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        EXPECT(rc == 0, gc.name);
        cudaGraphExec_t exec;
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int rep = 0; rep < 5; ++rep) {
            /* In-place: poison AND restore the pristine input state before EVERY replay. */
            poison_qnan(work);
            CHECK_CUDA(cudaMemcpyAsync(work.p, src_h.data(), rgb_bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> bits_replay;
            download_bits(work, bits_replay);
            EXPECT(bits_replay == bits_direct, gc.name); /* bit-exact across replays */
        }

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(stream));
    } else {
        EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm_buf.p, bm_buf.p, nullptr, dst_direct.p, W, H, &cfg, nullptr) == 0, gc.name);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint32_t> bits_direct;
        download_bits(dst_direct, bits_direct);

        DevBuf dst_replay(rgb_bytes);
        cudaStream_t stream;
        CHECK_CUDA(cudaStreamCreate(&stream));

        poison_qnan(dst_replay); /* poison before capture */
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        const int32_t rc = fdit_dodge_burn_apply_rgb_f32(src.p, dm_buf.p, bm_buf.p, nullptr, dst_replay.p, W, H, &cfg, stream);
        CHECK_CUDA(cudaGetLastError());
        cudaGraph_t graph;
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        EXPECT(rc == 0, gc.name);
        cudaGraphExec_t exec;
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int rep = 0; rep < 5; ++rep) {
            poison_qnan(dst_replay); /* poison before each replay */
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> bits_replay;
            download_bits(dst_replay, bits_replay);
            EXPECT(bits_replay == bits_direct, gc.name); /* bit-exact across replays */
        }

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(stream));
    }

    std::printf("PASS graph %-18s env=%d\n", gc.name, env_mode);
}

static void test_cuda_graph() {
    run_graph_case({ "oop_masked", false, false }, 0); /* SoL */
    run_graph_case({ "oop_masked", false, false }, 1); /* legacy */
    run_graph_case({ "inplace_masked", true, false }, 0);
    run_graph_case({ "inplace_masked", true, false }, 1);
    run_graph_case({ "d2d_zero_effect", false, true }, 0); /* SoL memcpy node */
    run_graph_case({ "d2d_zero_effect", false, true }, 1); /* legacy kernel passthrough */
    set_legacy_env(0);
}

/* ------------------------------------------------------------------ */
/* 0 B VRAM leak check x3 (SoL + legacy) after one warm-up cycle.       */
/* ------------------------------------------------------------------ */
static void test_zero_leak() {
    const int W = 4096, H = 4096;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3u * sizeof(float);
    const size_t mask_bytes = npix * sizeof(float);

    DevBuf src(rgb_bytes), dst(rgb_bytes), dm(mask_bytes), bm(mask_bytes);
    std::vector<float> ones(npix, 1.0f);
    upload(dm.p, ones); upload(bm.p, ones);
    std::vector<float> src_h(npix * 3u);
    fill_lcg(src_h.data(), src_h.size(), 0.0f, 1.0f, 31337u);
    upload(src.p, src_h);

    FditDodgeBurnConfig cfg; fdit_dodge_burn_default_config(&cfg);

    auto leak_cycle = [&](int env_mode, const char* tag) {
        set_legacy_env(env_mode);
        /* Warm up once before any memGetInfo delta assertion (hygiene rule 4). */
        EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst.p, W, H, &cfg, nullptr) == 0, tag);
        CHECK_CUDA(cudaDeviceSynchronize());

        size_t free_prev = 0, total = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_prev, &total));
        for (int cycle = 0; cycle < 3; ++cycle) {
            EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst.p, W, H, &cfg, nullptr) == 0, tag);
            CHECK_CUDA(cudaDeviceSynchronize());
            size_t free_now = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_now, &total));
            EXPECT(free_now == free_prev, "VRAM delta must be 0 B per cycle");
            free_prev = free_now;
        }
        std::printf("PASS zero_leak %s\n", tag);
    };

    leak_cycle(0, "sol");
    leak_cycle(1, "legacy");

    /* Zero-effect D2D fast path must also leak nothing across replays. */
    FditDodgeBurnConfig cfg_op0 = cfg; cfg_op0.opacity = 0.0f;
    set_legacy_env(0);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst.p, W, H, &cfg_op0, nullptr) == 0, "leak warmup d2d");
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_prev = 0, total = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_prev, &total));
    for (int cycle = 0; cycle < 3; ++cycle) {
        EXPECT(fdit_dodge_burn_apply_rgb_f32(src.p, dm.p, bm.p, nullptr, dst.p, W, H, &cfg_op0, nullptr) == 0, "leak d2d cycle");
        CHECK_CUDA(cudaDeviceSynchronize());
        size_t free_now = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_now, &total));
        EXPECT(free_now == free_prev, "D2D fast path VRAM delta must be 0 B per cycle");
        free_prev = free_now;
    }
    std::printf("PASS zero_leak sol_d2d\n");

    set_legacy_env(0);
}

/* ------------------------------------------------------------------ */
/* Interleaved ABBA 26MP (6240x4160) benchmark: SoL vs legacy.          */
/* ------------------------------------------------------------------ */
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2u == 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct BenchScenario {
    const char* name;
    bool linear;      /* input_is_linear */
    bool in_place;    /* dst == src work buffer */
    bool sparse;      /* ~15% elliptical portrait mask instead of dense ones */
    bool zero_effect; /* opacity == 0 => SoL D2D fast path */
};

static void test_bench_26mp() {
    const int W = 6240, H = 4160; /* 25.96 MP */
    const size_t N = (size_t)W * H;
    const size_t img_bytes = N * 3u * sizeof(float);
    const size_t plane_bytes = N * sizeof(float);

    float* d_src = nullptr; float* d_dst = nullptr; float* d_ip = nullptr; float* d_dm = nullptr; float* d_bm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, img_bytes));
    CHECK_CUDA(cudaMalloc(&d_dst, img_bytes));
    CHECK_CUDA(cudaMalloc(&d_ip, img_bytes));
    CHECK_CUDA(cudaMalloc(&d_dm, plane_bytes));
    CHECK_CUDA(cudaMalloc(&d_bm, plane_bytes));

    /* Populate VRAM with deterministic patterns (host vectors used ONLY for memcpy). */
    std::vector<float> rgb_h(N * 3u), dm_h(N), bm_h(N);
    fill_lcg(rgb_h.data(), rgb_h.size(), 0.0f, 1.0f, 31337u);
    for (size_t i = 0; i < N; ++i) { dm_h[i] = 1.0f; bm_h[i] = 1.0f; }
    CHECK_CUDA(cudaMemcpy(d_src, rgb_h.data(), rgb_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dm, dm_h.data(), dm_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bm, bm_h.data(), bm_h.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditDodgeBurnConfig cfg_dense; fdit_dodge_burn_default_config(&cfg_dense);
    FditDodgeBurnConfig cfg_lin = cfg_dense; cfg_lin.input_is_linear = 1;
    FditDodgeBurnConfig cfg_op0 = cfg_dense; cfg_op0.opacity = 0.0f;

    /* Warm up BOTH paths once before any timing (hygiene rule 4). */
    set_legacy_env(0);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(d_src, d_dm, d_bm, nullptr, d_dst, W, H, &cfg_dense, nullptr) == 0, "bench warmup SoL");
    set_legacy_env(1);
    EXPECT(fdit_dodge_burn_apply_rgb_f32(d_src, d_dm, d_bm, nullptr, d_dst, W, H, &cfg_dense, nullptr) == 0, "bench warmup legacy");
    set_legacy_env(0);
    CHECK_CUDA(cudaDeviceSynchronize());

    const BenchScenario scenarios[] = {
        { "dense_srgb_oop",   false, false, false, false },
        { "dense_linear_ip", true,  true,  false, false },
        { "sparse_15_ip",    false, true,  true,  false },
        { "sparse_15_oop",   false, false, true,  false },
        { "opacity0_d2d",    false, false, false, true  },
    };

    std::printf("INFO ABBA rounds=3 (SoL, legacy, legacy, SoL) at %dx%d\n", W, H);
    for (const BenchScenario& sc : scenarios) {
        const FditDodgeBurnConfig* cfgp = sc.linear ? &cfg_lin : (sc.zero_effect ? &cfg_op0 : &cfg_dense);

        if (sc.sparse) {
            /* ~15% elliptical portrait mask uploaded via H2D memcpy (sizeof-scaled byte count). */
            std::vector<float> sp(N);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const double nx = (static_cast<double>(x) / static_cast<double>(W)) - 0.5;
                    const double ny = (static_cast<double>(y) / static_cast<double>(H)) - 0.42;
                    sp[(size_t)y * W + x] = ((nx * nx) / (0.19 * 0.19) + (ny * ny) / (0.26 * 0.26) <= 1.0) ? 1.0f : 0.0f;
                }
            }
            CHECK_CUDA(cudaMemcpy(d_dm, sp.data(), sp.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bm, sp.data(), sp.size() * sizeof(float), cudaMemcpyHostToDevice));
        }

        std::vector<double> sol_ms, leg_ms;
        for (int round = 0; round < 3; ++round) {
            const int order[4] = { 0, 1, 1, 0 }; /* ABBA: SoL, legacy, legacy, SoL */
            for (int k = 0; k < 4; ++k) {
                const bool use_sol = (order[k] == 0);
                set_legacy_env(use_sol ? 0 : 1);

                float* src_p = d_src; float* dst_p = d_dst;
                if (sc.in_place) {
                    /* Restore the pristine input state OUTSIDE the timed window so every rep sees identical data. */
                    CHECK_CUDA(cudaMemcpyAsync(d_ip, d_src, img_bytes, cudaMemcpyDeviceToDevice, nullptr));
                    CHECK_CUDA(cudaDeviceSynchronize());
                    src_p = d_ip; dst_p = d_ip;
                }

                const double t0 = now_ms();
                EXPECT(fdit_dodge_burn_apply_rgb_f32(src_p, d_dm, d_bm, nullptr, dst_p, W, H, cfgp, nullptr) == 0, sc.name);
                CHECK_CUDA(cudaDeviceSynchronize());
                const double dt = now_ms() - t0;

                (use_sol ? sol_ms : leg_ms).push_back(dt);
            }
        }

        /* Restore dense masks for the next scenario. */
        if (sc.sparse) {
            CHECK_CUDA(cudaMemcpy(d_dm, dm_h.data(), dm_h.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_bm, bm_h.data(), bm_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        }

        const double sol_med = median_of(sol_ms), leg_med = median_of(leg_ms);
        EXPECT(sol_med > 0.0 && leg_med > 0.0, sc.name);
        std::printf("BENCH %-18s sol %.3f ms | legacy %.3f ms | speedup %.3fx\n",
                    sc.name, sol_med, leg_med, leg_med / sol_med);
    }

    set_legacy_env(0);
    CHECK_CUDA(cudaFree(d_src)); CHECK_CUDA(cudaFree(d_dst)); CHECK_CUDA(cudaFree(d_ip));
    CHECK_CUDA(cudaFree(d_dm)); CHECK_CUDA(cudaFree(d_bm));
    std::printf("PASS bench_26mp\n");
}

int main() {
    std::printf("== fdit-w31k dodge & burn Speed-of-Light suite ==\n");

    test_parity_matrix();
    test_hostile_inputs();
    test_error_codes_and_toggle();
    test_cuda_graph();
    test_zero_leak();
    test_bench_26mp();

    if (g_failures == 0) { std::printf("ALL TESTS PASSED\n"); return 0; }
    std::printf("%d FAILURE(S)\n", g_failures);
    return 1;
}
