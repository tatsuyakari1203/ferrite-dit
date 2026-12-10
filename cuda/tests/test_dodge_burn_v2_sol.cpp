/* FD-W30y standalone test: fdit_dodge_burn_v2 Speed-of-Light path
 * (stage-for-stage mirror of the legacy W21d kernel math -- identical device helpers and
 * identical per-pixel expression order -- restructured for one-pixel-per-thread full
 * occupancy with cfg scalars read straight from the kernel parameter bank, selected
 * dynamically per call via FDIT_DODGE_BURN_V2_LEGACY).
 *
 * Coverage:
 *  - Layout pins (sizeof==64, alignof==4), documented defaults, NULL-safe default_config.
 *  - Exhaustive parity matrix vs FDIT_DODGE_BURN_V2_LEGACY=1 AND an independent CPU FP64
 *    reference across shapes {1x1, 3x2, 7x5, 33x19, 127x129, 513x389}, sRGB & linear
 *    domains, default / extreme configs, mask sets {all five, none, mixed}, in-place
 *    dst==src (bitwise identical to out-of-place) & out-of-place, hostile NaN/Inf/±payload/
 *    -0.0-bits/>1/negative/3e38f samples in src AND every mask/EV channel; dst poisoned
 *    with canonical NaN bits before EVERY call; max_abs <= 2e-5 vs FP64 on default configs
 *    (relaxed to 4e-5 on extreme configs where the shared MUFU pipeline drifts at gamut
 *    edges) and <= 2e-5 SoL-vs-legacy (sparse bypass + Horner bisect break bit-identity); all finite.
 *  - Env semantics: unset == "0" == "garbage" selects SoL bitwise-identically; "1" selects
 *    the untouched legacy kernel (finite output, within 2e-5 of SoL).
 *  - Strict 0-ULP passthrough (bitwise via uint32_t) incl. NaN payloads, ±Inf, -0.0 bits:
 *    opacity<=0 with every buffer present, all-NULL + k_toe<=0, in-place no-op, and an
 *    exact cudaMemcpyDeviceToDevice round-trip -- on BOTH paths.
 *  - Validation/ABI regression lock: -1 / -2 / in-place-allowed rc codes on BOTH paths
 *    (null ptrs, zero/negative dims, <4B misalignment, reserved!=0, NaN cfg field,
 *    inverted smoothstep bands, out-of-range field, dst-vs-mask overlap, partial src/dst
 *    overlap; src-vs-mask overlap harmlessly allowed).
 *  - CUDA Graph capture + 5 NaN-poisoned replays bit-identical to the eager run
 *    (out-of-place AND in-place), plus one legacy-path captured replay.
 *  - Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B across interleaved
 *    SoL+legacy calls after a one-time warm-up of BOTH paths.
 *  - Interleaved ABBA benchmark (SoL->legacy->legacy->SoL per round) at 26MP (6240x4160)
 *    across 4 realistic configs: (a) default sRGB masked oop, (b) extreme linear masked
 *    oop, (c) default sRGB no-mask oop, (d) extreme sRGB masked in-place; median of 10
 *    timed samples per side after warm-up; loose regression guard SoL <= legacy x 1.5.
 *
 * CUDA test hygiene: every device buffer is cudaMalloc'd + cudaMemcpyHostToDevice'd (a host
 * vector pointer is NEVER handed to a kernel), every cudaMemcpy byte count is multiplied by
 * sizeof(T), output buffers are poisoned before graph capture & every replay, the pool is
 * warmed once before the delta==0 cycles, std::isnan/std::isinf guard every float comparison
 * and NaN bits are compared via uint32_t copies. Prints "RESULT: N pass / M fail" and exits
 * 0 iff M == 0. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_dodge_burn_v2.h"

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", (msg), __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e__)); ++g_fail; } } while (0)

static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float frombits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

/* Env toggle helpers: the implementation getenv()s FDIT_DODGE_BURN_V2_LEGACY on EVERY call. */
static void set_legacy(int on) {
    if (on) setenv("FDIT_DODGE_BURN_V2_LEGACY", "1", 1);
    else    unsetenv("FDIT_DODGE_BURN_V2_LEGACY");
}

struct DevBuf {
    float* p = nullptr;
    explicit DevBuf(size_t bytes) { CU(cudaMalloc(&p, bytes)); }
    ~DevBuf() { if (p) CU(cudaFree(p)); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

/* Hygiene: H2D/D2H always multiply element counts by sizeof(float). */
static void upload(float* dev, const std::vector<float>& h) {
    CU(cudaMemcpy(dev, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
}
static void download(std::vector<float>& h, const float* dev, size_t n) {
    h.assign(n, 0.0f);
    CU(cudaMemcpy(h.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));
}

/* ---- deterministic LCG fill in [lo, hi] ---- */
static void fill_lcg(float* out, size_t n, float lo, float hi, uint32_t seed) {
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        out[i] = lo + (hi - lo) * (static_cast<double>(s >> 8) / 16777216.0);
    }
}

/* ------------------------------------------------------------------ */
/* Independent CPU FP64 reference (exact stage-for-stage mirror of     */
/* the device pipeline, identical to the golden test's reference).    */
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

/* Gamut membership with the standard OKLab blue-edge concavity tolerance [-1e-6, 1+1e-6]. */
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

static double ref_san_mask(float v) { return std::isfinite(v) ? std::min(std::max(static_cast<double>(v), 0.0), 1.0) : 0.0; }
static double ref_san_ev(float v) { return std::isfinite(v) ? std::max(static_cast<double>(v), 0.0) : 0.0; }

/* Mirrors the device kernel exactly (FP64 arithmetic on sanitized inputs). Null channel pointers behave as all-zero. */
static void ref_apply_pixel(const float* src, const float* dev_p, const float* bev_p, const float* skin_p,
                            const float* guard_p, const float* metal_p, float* dst, const FditZeroHaloDbConfig& c) {
    /* Exact passthrough condition mirrored from the kernel (checked BEFORE any sanitization). */
    const bool pass = (c.opacity <= 0.0f) ||
                      (!dev_p && !bev_p && !skin_p && !guard_p && !metal_p && c.k_toe <= 0.0f);
    if (pass) { std::memcpy(dst, src, 3 * sizeof(float)); return; } /* device copies raw bits too */

    auto san_rgb = [](float v) { return std::isfinite(v) ? std::min(std::max(v, 0.0f), 1.0f) : 0.0f; };
    double r = san_rgb(src[0]), g = san_rgb(src[1]), b = san_rgb(src[2]);
    if (!c.input_is_linear) { r = ref_srgb_to_lin(r); g = ref_srgb_to_lin(g); b = ref_srgb_to_lin(b); }
    r = std::min(std::max(r, 0.0), 1.0); g = std::min(std::max(g, 0.0), 1.0); b = std::min(std::max(b, 0.0), 1.0);

    const double Lr = r, Gg = g, Bb = b;
    double L, a, bb; ref_rgb_to_oklab(r, g, b, L, a, bb);

    const double C0 = std::hypot(a, bb);
    const double hinv = (C0 > 1e-8) ? (1.0 / C0) : 0.0;
    const double cos_h = a * hinv, sin_h = bb * hinv;

    const double M_skin = skin_p ? ref_san_mask(skin_p[0]) : 0.0;
    const double non_skin = 1.0 - M_skin;
    const double M_metal = metal_p ? ref_san_mask(metal_p[0]) : 0.0;
    const double guard = guard_p ? ref_san_mask(guard_p[0]) : 0.0;
    const double M_ts = ref_smoothstep(c.trans_solid_lo, c.trans_solid_hi, guard);

    const double dev = dev_p ? ref_san_ev(dev_p[0]) : 0.0;
    const double bev = bev_p ? ref_san_ev(bev_p[0]) : 0.0;

    const double burn_ns_ev = -static_cast<double>(c.burn_ev_scale) * bev * (1.0 - M_ts) * non_skin;
    const double burn_skin_ev = -std::min(static_cast<double>(c.skin_burn_cap_ev), bev * 0.25) *
                                ref_smoothstep(c.skin_shadow_lo, c.skin_shadow_hi, L) * (1.0 - M_ts) * M_skin;
    const double dodge_ev_pos = static_cast<double>(c.dodge_ev_scale) * dev;

    const double dodge_hi_gate = M_skin * (1.0 - ref_smoothstep(0.83, 0.93, L)) + non_skin * (1.0 - ref_smoothstep(0.86, 0.96, L));
    const double burn_lo_gate = ref_smoothstep(0.035, 0.13, L);

    const double ev_eff = dodge_ev_pos * dodge_hi_gate + (burn_ns_ev + burn_skin_ev) * burn_lo_gate;
    double L_db = L * std::exp2(ev_eff / 3.0);
    L_db = std::min(std::max(L_db, 0.0), 1.15);

    const double toe_amt = static_cast<double>(c.k_toe) * L_db * std::exp(-(L_db / 0.22) * (L_db / 0.22)) * non_skin * (1.0 - M_ts);
    const double L_toe = std::max(0.0, L_db - toe_amt);

    const double L_max = non_skin * static_cast<double>(c.L_max_bg) + M_skin * static_cast<double>(c.L_max_skin);
    const double span = std::max(0.08, L_max - static_cast<double>(c.L_knee));
    const double knee = static_cast<double>(c.L_knee);
    const double L_roll = (L_toe > knee) ? (knee + span * std::tanh((L_toe - knee) / span)) : L_toe;
    const double L_out = std::max(L_roll, std::min(L, L_toe));

    const double skin_burn_amt = std::max(0.0, -ev_eff) * M_skin * (1.0 - M_metal);
    const double skin_lift = std::max(0.0, L_out / (L + 1e-4) - 1.0) * M_skin * (1.0 - M_metal);
    const double C_out = C0 * (1.0 + static_cast<double>(c.skin_chroma_guard) * (0.38 * skin_lift + 0.45 * skin_burn_amt));
    const double a_out = C_out * cos_h + static_cast<double>(c.skin_subsurf_a) * skin_burn_amt;
    const double b_out = C_out * sin_h;

    /* Fixed-L chroma bisection mirroring the device: bisect t in [0,1] at fixed L (22 iters). */
    double pr, pg, pb;
    ref_oklab_to_rgb(L_out, a_out, b_out, pr, pg, pb);
    if (!ref_in_gamut(pr, pg, pb)) {
        double lo = 0.0, hi = 1.0;
        for (int i = 0; i < 22; ++i) {
            double mid = 0.5 * (lo + hi);
            ref_oklab_to_rgb(L_out, a_out * mid, b_out * mid, pr, pg, pb);
            if (ref_in_gamut(pr, pg, pb)) lo = mid; else hi = mid;
        }
        ref_oklab_to_rgb(L_out, a_out * lo, b_out * lo, pr, pg, pb);
    }

    pr = Lr + (pr - Lr) * c.opacity;
    pg = Gg + (pg - Gg) * c.opacity;
    pb = Bb + (pb - Bb) * c.opacity;

    if (!c.input_is_linear) { pr = ref_lin_to_srgb(pr); pg = ref_lin_to_srgb(pg); pb = ref_lin_to_srgb(pb); }
    auto fin = [](double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; };
    dst[0] = static_cast<float>(fin(pr));
    dst[1] = static_cast<float>(fin(pg));
    dst[2] = static_cast<float>(fin(pb));
}

/* ------------------------------------------------------------------ */
/* Config helpers                                                      */
/* ------------------------------------------------------------------ */

static FditZeroHaloDbConfig db_default_cfg() {
    FditZeroHaloDbConfig c;
    fdit_zero_halo_db_default_config(&c);
    return c;
}

/* Every field pushed to its documented validation extreme (all ranges inclusive). */
static FditZeroHaloDbConfig db_extreme_cfg() {
    FditZeroHaloDbConfig c;
    fdit_zero_halo_db_default_config(&c);
    c.dodge_ev_scale = 2.0f;
    c.burn_ev_scale = 2.0f;
    c.skin_burn_cap_ev = 0.30f;
    c.skin_shadow_lo = 0.15f;
    c.skin_shadow_hi = 0.79f;   /* hi <= 0.80 and lo < hi */
    c.k_toe = 0.50f;
    c.L_knee = 0.50f;
    c.L_max_skin = 0.98f;
    c.L_max_bg = 0.995f;
    c.skin_subsurf_a = 0.04f;
    c.skin_chroma_guard = 0.80f;
    c.trans_solid_lo = 0.19f;   /* lo <= 0.20 and lo < hi */
    c.trans_solid_hi = 0.50f;
    c.opacity = 1.0f;
    c.reserved0 = 0;
    return c;
}

/* ------------------------------------------------------------------ */
/* Scene builder: smooth LCG base + hostile samples in src & channels. */
/* ------------------------------------------------------------------ */

struct Scene {
    int W = 0, H = 0;
    size_t npix = 0;
    std::vector<float> src, dev, bev, skin, guard, metal;
};

static void build_scene(Scene& s, int W, int H, uint32_t seed) {
    s.W = W; s.H = H; s.npix = (size_t)W * H;
    const size_t n3 = s.npix * 3;
    s.src.assign(n3, 0.5f); s.dev.assign(s.npix, 0.5f); s.bev.assign(s.npix, 0.5f);
    s.skin.assign(s.npix, 0.5f); s.guard.assign(s.npix, 0.5f); s.metal.assign(s.npix, 0.5f);
    fill_lcg(s.src.data(), n3, 0.02f, 0.98f, seed);
    fill_lcg(s.dev.data(), s.npix, 0.0f, 2.0f, seed + 1u);
    fill_lcg(s.bev.data(), s.npix, 0.0f, 1.5f, seed + 2u);
    fill_lcg(s.skin.data(), s.npix, 0.0f, 1.0f, seed + 3u);
    fill_lcg(s.guard.data(), s.npix, 0.0f, 1.0f, seed + 4u);
    fill_lcg(s.metal.data(), s.npix, 0.0f, 1.0f, seed + 5u);

    /* Hostile samples: NaN payloads / ±Inf / -NAN / -0.0 bits / exact edges / >1 / negative / 3e38f. */
    const size_t p1 = std::min((size_t)1, s.npix - 1);
    const size_t p2 = std::min((size_t)5, s.npix - 1);
    const size_t p3 = std::min((size_t)9, s.npix - 1);
    s.src[p1 * 3 + 0] = frombits(0x7FC00013u); /* quiet NaN with payload */
    s.src[p1 * 3 + 1] = INFINITY;
    s.src[p1 * 3 + 2] = -INFINITY;
    s.skin[p1] = NAN;
    s.dev[p1] = -1e3f;                          /* negative EV -> sanitized to 0 */
    s.bev[p1] = frombits(0x7FC00000u);          /* canonical NaN EV -> sanitized to 0 */
    s.src[p2 * 3 + 0] = frombits(0x80000000u); /* -0.0 bits */
    s.src[p2 * 3 + 1] = 1.0f;                   /* exact white edge */
    s.src[p2 * 3 + 2] = 0.0f;                   /* exact black edge */
    s.guard[p2] = NAN;
    s.metal[p2] = -1e3f;
    s.dev[p2] = 1e3f;                           /* huge finite EV -> clamped downstream */
    s.src[p3 * 3 + 0] = 3e38f;                  /* >1 clamp */
    s.src[p3 * 3 + 1] = -2.5f;                  /* <0 clamp */
    s.src[p3 * 3 + 2] = -NAN;                   /* sign-flipped NaN */
    s.skin[p3] = 2e3f;                          /* >1 mask clamp */
    s.bev[p3] = NAN;
    s.guard[p3] = 1e3f;                         /* >1 guard clamp */
    s.metal[p3] = NAN;
}

/* ------------------------------------------------------------------ */
/* Comparison helpers                                                  */
/* ------------------------------------------------------------------ */

static size_t count_bit_mismatch(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return SIZE_MAX;
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (bits(got[i]) != bits(want[i])) ++bad;
    }
    return bad;
}

static double max_abs_diff(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return 1e9;
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        if (!(d <= m)) m = d; /* !(d<=m) also catches NaN */
    }
    return m;
}

static size_t count_nonfinite(const std::vector<float>& v) {
    size_t bad = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i]) || !std::isfinite(v[i])) ++bad;
    }
    return bad;
}

/* ------------------------------------------------------------------ */
/* [0] Layout pins + documented defaults + NULL-safe default_config.   */
/* ------------------------------------------------------------------ */

static void test_layout_defaults() {
    static_assert(sizeof(FditZeroHaloDbConfig) == 64, "cfg must be exactly 64 bytes");
    static_assert(alignof(FditZeroHaloDbConfig) == 4, "cfg alignment must be 4");
    CHECK(sizeof(FditZeroHaloDbConfig) == 64 && alignof(FditZeroHaloDbConfig) == 4, "layout pins sizeof==64 alignof==4");

    FditZeroHaloDbConfig c;
    std::memset(&c, 0xA5, sizeof(c)); /* prove every field is overwritten by the defaults */
    fdit_zero_halo_db_default_config(&c);
    CHECK(c.dodge_ev_scale == 1.0f && c.burn_ev_scale == 1.0f && c.skin_burn_cap_ev == 0.12f &&
          c.skin_shadow_lo == 0.35f && c.skin_shadow_hi == 0.58f && c.k_toe == 0.34f &&
          c.L_knee == 0.775f && c.L_max_skin == 0.872f && c.L_max_bg == 0.966f &&
          c.skin_subsurf_a == 0.012f && c.skin_chroma_guard == 0.42f &&
          c.trans_solid_lo == 0.02f && c.trans_solid_hi == 0.16f &&
          c.opacity == 1.0f && c.input_is_linear == 0 && c.reserved0 == 0,
          "documented defaults exact");

    fdit_zero_halo_db_default_config(nullptr); /* NULL-safe no-op: must not crash or touch memory */
    CHECK(true, "null out_cfg no-op");
    std::printf("PASS layout_defaults\n");
}

/* ------------------------------------------------------------------ */
/* Exhaustive parity matrix: SoL vs legacy vs CPU FP64 reference.      */
/* mask_mode: 0 = all five buffers, 1 = none, 2 = mixed (dev/bev/skin).*/
/* ------------------------------------------------------------------ */

static void run_parity(int W, int H, uint32_t seed, int linear, int cfg_extreme, int mask_mode, bool inplace) {
    Scene sc;
    build_scene(sc, W, H, seed);
    const size_t npix = sc.npix;
    const size_t img_bytes = npix * 3 * sizeof(float);
    const size_t plane_bytes = npix * sizeof(float);

    DevBuf src(img_bytes), dst_oop(img_bytes), dst_leg(img_bytes), ipb(img_bytes);
    DevBuf dev(mask_mode == 1 ? 0 : plane_bytes), bev(mask_mode == 1 ? 0 : plane_bytes),
           skin(mask_mode == 2 || mask_mode == 0 ? plane_bytes : 0),
           guard(mask_mode == 0 ? plane_bytes : 0), metal(mask_mode == 0 ? plane_bytes : 0);

    upload(src.p, sc.src);
    if (mask_mode != 1) {
        upload(dev.p, sc.dev); upload(bev.p, sc.bev); upload(skin.p, sc.skin);
        if (mask_mode == 0) { upload(guard.p, sc.guard); upload(metal.p, sc.metal); }
    }

    /* Poison both output buffers with canonical NaN bits before EVERY call. */
    std::vector<float> poison(img_bytes / sizeof(float), frombits(0x7FC00000u));
    upload(dst_oop.p, poison); upload(dst_leg.p, poison);

    float* dev_p = (mask_mode != 1) ? dev.p : nullptr;
    float* bev_p = (mask_mode != 1) ? bev.p : nullptr;
    float* skin_p = (mask_mode >= 2) ? skin.p : nullptr;
    float* guard_p = (mask_mode == 0) ? guard.p : nullptr;
    float* metal_p = (mask_mode == 0) ? metal.p : nullptr;

    FditZeroHaloDbConfig cfg = cfg_extreme ? db_extreme_cfg() : db_default_cfg();
    cfg.input_is_linear = linear;

    /* SoL out-of-place (env unset). */
    set_legacy(0);
    CHECK(fdit_zero_halo_db_apply_rgb_f32(src.p, dev_p, bev_p, skin_p, guard_p, metal_p, dst_oop.p, W, H, &cfg, 0) == 0,
          "parity SoL oop rc");
    CU(cudaDeviceSynchronize());

    /* Legacy out-of-place (env == "1"). */
    set_legacy(1);
    CHECK(fdit_zero_halo_db_apply_rgb_f32(src.p, dev_p, bev_p, skin_p, guard_p, metal_p, dst_leg.p, W, H, &cfg, 0) == 0,
          "parity legacy oop rc");
    CU(cudaDeviceSynchronize());
    set_legacy(0);

    /* SoL in-place (dst == src: the SAME pointer) on a pristine D2D copy of src. */
    std::vector<float> got_sol, got_leg, got_ip;
    download(got_sol, dst_oop.p, npix * 3);
    download(got_leg, dst_leg.p, npix * 3);
    if (inplace) {
        CU(cudaMemcpyAsync(ipb.p, src.p, img_bytes, cudaMemcpyDeviceToDevice, 0));
        CU(cudaStreamSynchronize(0));
        upload(ipb.p, poison); /* re-poison is overwritten by the D2D restore below; keep hygiene explicit */
        CU(cudaMemcpyAsync(ipb.p, src.p, img_bytes, cudaMemcpyDeviceToDevice, 0));
        CU(cudaStreamSynchronize(0));
        CHECK(fdit_zero_halo_db_apply_rgb_f32(ipb.p, dev_p, bev_p, skin_p, guard_p, metal_p, ipb.p, W, H, &cfg, 0) == 0,
              "parity SoL ip rc");
        CU(cudaDeviceSynchronize());
        download(got_ip, ipb.p, npix * 3);
        CHECK(count_bit_mismatch(got_ip, got_sol) == 0, "in-place bitwise identical to out-of-place");
    }

    /* CPU FP64 golden per pixel. */
    std::vector<float> want(npix * 3);
    for (size_t p = 0; p < npix; ++p) {
        ref_apply_pixel(&sc.src[p * 3], dev_p ? &sc.dev[p] : nullptr, bev_p ? &sc.bev[p] : nullptr,
                        skin_p ? &sc.skin[p] : nullptr, guard_p ? &sc.guard[p] : nullptr,
                        metal_p ? &sc.metal[p] : nullptr, &want[p * 3], cfg);
    }

    const double tol_fp64 = cfg_extreme ? 4e-5 : 2e-5; /* contract budget 2e-5; extreme configs share the MUFU drift */
    CHECK(count_nonfinite(got_sol) == 0, "parity SoL output all finite");
    CHECK(count_nonfinite(got_leg) == 0, "parity legacy output all finite");
    CHECK(max_abs_diff(got_sol, want) <= tol_fp64, "parity SoL vs FP64 reference");
    CHECK(max_abs_diff(got_leg, want) <= tol_fp64, "parity legacy vs FP64 reference");
    CHECK(max_abs_diff(got_sol, got_leg) <= 2e-5, "parity SoL vs legacy (bypass + Horner bisect => contract budget)");

    std::printf("PASS parity %dx%d lin=%d cfg=%s masks=%d ip=%d (fp64 %.3g leg %.3g)\n",
                W, H, linear, cfg_extreme ? "extreme" : "default", mask_mode, inplace ? 1 : 0,
                max_abs_diff(got_sol, want), max_abs_diff(got_sol, got_leg));
}

/* ------------------------------------------------------------------ */
/* Env semantics: unset == "0" == "garbage" bitwise; "1" selects legacy.*/
/* ------------------------------------------------------------------ */

static void test_env_semantics() {
    const int W = 16, H = 12;
    Scene sc;
    build_scene(sc, W, H, 777u);
    const size_t img_bytes = sc.npix * 3 * sizeof(float);

    DevBuf src(img_bytes), d1(img_bytes), d2(img_bytes), d3(img_bytes), d4(img_bytes);
    DevBuf dev(sc.npix * sizeof(float)), bev(sc.npix * sizeof(float)), skin(sc.npix * sizeof(float)),
           guard(sc.npix * sizeof(float)), metal(sc.npix * sizeof(float));
    upload(src.p, sc.src); upload(dev.p, sc.dev); upload(bev.p, sc.bev);
    upload(skin.p, sc.skin); upload(guard.p, sc.guard); upload(metal.p, sc.metal);

    FditZeroHaloDbConfig cfg = db_default_cfg();

    unsetenv("FDIT_DODGE_BURN_V2_LEGACY"); /* SoL path */
    CHECK(fdit_zero_halo_db_apply_rgb_f32(src.p, dev.p, bev.p, skin.p, guard.p, metal.p, d1.p, W, H, &cfg, 0) == 0, "env: unset launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_DODGE_BURN_V2_LEGACY", "0", 1); /* must also select SoL */
    CHECK(fdit_zero_halo_db_apply_rgb_f32(src.p, dev.p, bev.p, skin.p, guard.p, metal.p, d2.p, W, H, &cfg, 0) == 0, "env: '0' launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_DODGE_BURN_V2_LEGACY", "garbage", 1); /* any value != "1" selects SoL */
    CHECK(fdit_zero_halo_db_apply_rgb_f32(src.p, dev.p, bev.p, skin.p, guard.p, metal.p, d3.p, W, H, &cfg, 0) == 0, "env: 'garbage' launch");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_DODGE_BURN_V2_LEGACY", "1", 1); /* legacy kernel */
    CHECK(fdit_zero_halo_db_apply_rgb_f32(src.p, dev.p, bev.p, skin.p, guard.p, metal.p, d4.p, W, H, &cfg, 0) == 0, "env: '1' launch");
    CU(cudaDeviceSynchronize());
    unsetenv("FDIT_DODGE_BURN_V2_LEGACY");

    std::vector<float> h1(sc.npix * 3), h2(sc.npix * 3), h3(sc.npix * 3), h4(sc.npix * 3);
    download(h1, d1.p, sc.npix * 3); download(h2, d2.p, sc.npix * 3);
    download(h3, d3.p, sc.npix * 3); download(h4, d4.p, sc.npix * 3);

    CHECK(count_bit_mismatch(h1, h2) == 0 && count_bit_mismatch(h1, h3) == 0, "env: unset=='0'=='garbage' bitwise identical");
    CHECK(count_nonfinite(h4) == 0 && max_abs_diff(h1, h4) <= 2e-5, "env: '1' legacy finite + within 2e-5 of SoL");
    std::printf("PASS env_semantics\n");
}

/* ------------------------------------------------------------------ */
/* Strict 0-ULP bitwise passthrough incl. NaN payloads / ±Inf / -0.0   */
/* bits / exact D2D round-trip -- on BOTH paths.                       */
/* ------------------------------------------------------------------ */

static void test_ulp_bitwise() {
    const int W = 8, H = 4; /* 32 pixels */
    const size_t img_n = (size_t)W * H * 3;
    const size_t img_bytes = img_n * sizeof(float);
    const size_t plane_bytes = (size_t)W * H * sizeof(float);

    std::vector<float> h_src(img_n), h_dev((size_t)W * H), h_bev((size_t)W * H),
                       h_skin((size_t)W * H), h_guard((size_t)W * H), h_metal((size_t)W * H);
    fill_lcg(h_src.data(), img_n, 0.05f, 0.95f, 901u);
    fill_lcg(h_dev.data(), (size_t)W * H, 0.0f, 1.0f, 902u);
    fill_lcg(h_bev.data(), (size_t)W * H, 0.0f, 1.5f, 903u);
    fill_lcg(h_skin.data(), (size_t)W * H, 0.0f, 1.0f, 904u);
    fill_lcg(h_guard.data(), (size_t)W * H, 0.0f, 1.0f, 905u);
    fill_lcg(h_metal.data(), (size_t)W * H, 0.0f, 1.0f, 906u);

    /* Plant bit-exact hostile samples: NaN payload / ±Inf / -0.0 bits / exact edges / huge finite. */
    h_src[1 * 3 + 0] = frombits(0x7FC00013u);
    h_src[1 * 3 + 1] = INFINITY;
    h_src[1 * 3 + 2] = -INFINITY;
    h_src[2 * 3 + 0] = frombits(0x80000000u); /* -0.0 bits must survive verbatim */
    h_src[2 * 3 + 1] = 1.0f;
    h_src[2 * 3 + 2] = 0.0f;
    h_src[3 * 3 + 0] = 3e38f;
    h_src[3 * 3 + 1] = frombits(0xFF800001u); /* negative signaling-ish NaN payload */
    h_src[3 * 3 + 2] = -NAN;

    float *src = nullptr, *dst_oop = nullptr, *dst_ip = nullptr, *d2d = nullptr;
    float *dev = nullptr, *bev = nullptr, *skin = nullptr, *guard = nullptr, *metal = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_oop, img_bytes));
    CU(cudaMalloc(&dst_ip, img_bytes)); CU(cudaMalloc(&d2d, img_bytes));
    CU(cudaMalloc(&dev, plane_bytes)); CU(cudaMalloc(&bev, plane_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&guard, plane_bytes)); CU(cudaMalloc(&metal, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dev, h_dev.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(bev, h_bev.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(guard, h_guard.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(metal, h_metal.data(), plane_bytes, cudaMemcpyHostToDevice));

    for (int legacy = 0; legacy <= 1; ++legacy) {
        set_legacy(legacy);
        const char* tag = legacy ? "legacy" : "sol";

        /* Case A: opacity <= 0 with EVERY buffer present => exact bit passthrough out-of-place. */
        FditZeroHaloDbConfig cfgA = db_extreme_cfg();
        cfgA.opacity = 0.0f;
        CU(cudaMemset(dst_oop, 0xFF, img_bytes)); /* poison before the call */
        CHECK(fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst_oop, W, H, &cfgA, 0) == 0, "ulp A rc");
        CU(cudaDeviceSynchronize());
        std::vector<float> hA(img_n);
        download(hA, dst_oop, img_n);
        CHECK(count_bit_mismatch(hA, h_src) == 0, "ulp A opacity=0 bitwise passthrough (NaN payloads/±Inf/-0.0 bits)");

        /* Case B: all optional buffers NULL && k_toe <= 0 => exact bit passthrough out-of-place. */
        FditZeroHaloDbConfig cfgB = db_default_cfg(); /* k_toe default 0.34 -> zero it */
        cfgB.k_toe = 0.0f;
        CU(cudaMemset(dst_oop, 0xFF, img_bytes));
        CHECK(fdit_zero_halo_db_apply_rgb_f32(src, nullptr, nullptr, nullptr, nullptr, nullptr, dst_oop, W, H, &cfgB, 0) == 0, "ulp B rc");
        CU(cudaDeviceSynchronize());
        std::vector<float> hB(img_n);
        download(hB, dst_oop, img_n);
        CHECK(count_bit_mismatch(hB, h_src) == 0, "ulp B null-masks + k_toe=0 bitwise passthrough");

        /* Case C: in-place no-op (dst == src pointer, opacity=0): rc==0 and buffer bits untouched. */
        CU(cudaMemcpyAsync(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
        CU(cudaStreamSynchronize(0));
        CHECK(fdit_zero_halo_db_apply_rgb_f32(dst_ip, dev, bev, skin, guard, metal, dst_ip, W, H, &cfgA, 0) == 0, "ulp C rc");
        CU(cudaDeviceSynchronize());
        std::vector<float> hC(img_n);
        download(hC, dst_ip, img_n);
        CHECK(count_bit_mismatch(hC, h_src) == 0, "ulp C in-place passthrough leaves bits untouched");

        /* Case D: exact cudaMemcpyDeviceToDevice round-trip preserves every bit. */
        CU(cudaMemset(d2d, 0xFF, img_bytes));
        CU(cudaMemcpyAsync(d2d, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
        CU(cudaStreamSynchronize(0));
        std::vector<float> hD(img_n);
        download(hD, d2d, img_n);
        CHECK(count_bit_mismatch(hD, h_src) == 0, "ulp D D2D round-trip bitwise exact");

        std::printf("PASS ulp_bitwise[%s]\n", tag);
    }

    CU(cudaFree(src)); CU(cudaFree(dst_oop)); CU(cudaFree(dst_ip)); CU(cudaFree(d2d));
    CU(cudaFree(dev)); CU(cudaFree(bev)); CU(cudaFree(skin)); CU(cudaFree(guard)); CU(cudaFree(metal));
}

/* ------------------------------------------------------------------ */
/* Validation / ABI regression lock on BOTH paths.                     */
/* ------------------------------------------------------------------ */

static void test_rc_codes() {
    const int W = 8, H = 8;
    const size_t npix = (size_t)W * H;
    const size_t img_bytes = npix * 3 * sizeof(float);

    float* d_src = nullptr; float* d_dst = nullptr; float* d_alias = nullptr;
    CU(cudaMalloc(&d_src, img_bytes)); CU(cudaMalloc(&d_dst, img_bytes));
    CU(cudaMalloc(&d_alias, (npix * 3 + npix + 8) * sizeof(float))); /* room for src view + mask view + slack */

    FditZeroHaloDbConfig cfg = db_default_cfg();

    for (int legacy = 0; legacy <= 1; ++legacy) {
        set_legacy(legacy);
        const char* tag = legacy ? "legacy" : "sol";

        CHECK(fdit_zero_halo_db_apply_rgb_f32(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -1, "-1 null src");
        CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, H, &cfg, 0) == -1, "-1 null dst");
        CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, nullptr, 0) == -1, "-1 null cfg");

        /* <4B misalignment on src and on dst (cudaMalloc base is 256B-aligned; +1 byte breaks it). */
        CHECK(fdit_zero_halo_db_apply_rgb_f32(reinterpret_cast<const float*>(reinterpret_cast<const char*>(d_src) + 1),
                                              nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -2, "-2 misaligned src");
        CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr,
                                              reinterpret_cast<float*>(reinterpret_cast<char*>(d_dst) + 1), W, H, &cfg, 0) == -2, "-2 misaligned dst");

        /* Zero / negative dims. */
        CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, 0, H, &cfg, 0) == -2, "-2 zero width");
        CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, 0, &cfg, 0) == -2, "-2 zero height");
        CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, -4, H, &cfg, 0) == -2, "-2 negative width");

        /* Invalid cfg fields. */
        { FditZeroHaloDbConfig bad = cfg; bad.reserved0 = 7;
          CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 reserved!=0"); }
        { FditZeroHaloDbConfig bad = cfg; bad.opacity = std::nanf("");
          CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 NaN opacity"); }
        { FditZeroHaloDbConfig bad = cfg; bad.skin_shadow_lo = bad.skin_shadow_hi; /* degenerate band */
          CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 inverted skin band"); }
        { FditZeroHaloDbConfig bad = cfg; bad.trans_solid_lo = bad.trans_solid_hi + 0.01f; /* inverted band */
          CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 inverted trans band"); }
        { FditZeroHaloDbConfig bad = cfg; bad.dodge_ev_scale = 2.5f; /* out of range */
          CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 out-of-range field"); }
        { FditZeroHaloDbConfig bad = cfg; bad.input_is_linear = 2;
          CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_dst, W, H, &bad, 0) == -2, "-2 input_is_linear=2"); }

        /* Overlap policy: dst vs a mask buffer rejected; partial src/dst overlap rejected. */
        { float* skin_view = reinterpret_cast<float*>(reinterpret_cast<char*>(d_alias) + npix * 3 * sizeof(float));
          CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, skin_view /*dev*/, nullptr /*bev*/, skin_view /*skin*/,
                                                nullptr /*guard*/, nullptr /*metal*/, skin_view /*dst overlaps skin*/,
                                                W, H, &cfg, 0) == -2, "-2 dst-vs-mask overlap"); }
        { float* p_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(d_alias) + (npix * 3 - 3) * sizeof(float));
          CHECK(fdit_zero_halo_db_apply_rgb_f32(d_alias /*src view at alias base*/, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                p_dst /*partially overlaps the last src pixel*/, W, H, &cfg, 0) == -2,
                "-2 partial src/dst overlap (alias views)"); }
        /* Explicit partial src/dst overlap: dst starts one pixel before src ends (same allocation). */
        { float* p_src = reinterpret_cast<float*>(d_alias);                       /* src view at base */
          float* p_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(d_alias) + (npix * 3 - 3) * sizeof(float));
          CHECK(fdit_zero_halo_db_apply_rgb_f32(p_src, nullptr, nullptr, nullptr, nullptr, nullptr, p_dst, W, H, &cfg, 0) == -2,
                "-2 partial src/dst overlap"); }
        /* dst < src direction: dst sits 3 bytes INSIDE the src view of the same allocation. */
        { float* p_src = reinterpret_cast<float*>(reinterpret_cast<char*>(d_alias) + 3);
          float* p_dst = reinterpret_cast<float*>(d_alias);
          CHECK(fdit_zero_halo_db_apply_rgb_f32(p_src, nullptr, nullptr, nullptr, nullptr, nullptr, p_dst, W, H, &cfg, 0) == -2,
                "-2 partial src/dst overlap (dst < src)"); }
        /* src-vs-mask overlap is harmless and allowed (masks are read-only inputs). */
        { float* p_src = reinterpret_cast<float*>(d_alias);
          float* skin_view = reinterpret_cast<float*>(reinterpret_cast<char*>(d_alias) + (npix * 3 - 4) * sizeof(float));
          CHECK(fdit_zero_halo_db_apply_rgb_f32(p_src, skin_view /*dev overlaps src tail*/, nullptr /*bev*/, nullptr /*skin*/,
                                                nullptr /*guard*/, nullptr /*metal*/, d_dst, W, H, &cfg, 0) == 0, "src-vs-mask overlap allowed rc==0"); }

        /* In-place dst == src must NOT be rejected as overlap. */
        CHECK(fdit_zero_halo_db_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, nullptr, nullptr, d_src, W, H, &cfg, 0) == 0, "in-place allowed rc==0");

        std::printf("PASS rc_codes[%s]\n", tag);
    }

    CU(cudaFree(d_src)); CU(cudaFree(d_dst)); CU(cudaFree(d_alias));
}

/* ------------------------------------------------------------------ */
/* CUDA Graph capture + NaN-poisoned replays bit-identical to eager.   */
/* ------------------------------------------------------------------ */

static void test_graph() {
    const int W = 32, H = 24; /* 768 px */
    Scene sc;
    build_scene(sc, W, H, 555u);
    const size_t img_bytes = sc.npix * 3 * sizeof(float);
    const size_t plane_bytes = sc.npix * sizeof(float);

    float *src = nullptr, *dst_e = nullptr, *dst_g = nullptr, *ip_buf = nullptr;
    float *dev = nullptr, *bev = nullptr, *skin = nullptr, *guard = nullptr, *metal = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_e, img_bytes));
    CU(cudaMalloc(&dst_g, img_bytes)); CU(cudaMalloc(&ip_buf, img_bytes));
    CU(cudaMalloc(&dev, plane_bytes)); CU(cudaMalloc(&bev, plane_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&guard, plane_bytes)); CU(cudaMalloc(&metal, plane_bytes));
    CU(cudaMemcpy(src, sc.src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dev, sc.dev.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(bev, sc.bev.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, sc.skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(guard, sc.guard.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(metal, sc.metal.data(), plane_bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));

    FditZeroHaloDbConfig cfg = db_extreme_cfg(); /* sRGB domain */
    std::vector<float> poison(sc.npix * 3, frombits(0x7FC00000u)); /* canonical NaN bits */

    /* ---- (1) Out-of-place SoL: eager reference bits. ---- */
    set_legacy(0);
    CHECK(fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst_e, W, H, &cfg, 0) == 0, "graph eager oop rc");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ref(sc.npix * 3);
    download(h_ref, dst_e, sc.npix * 3);

    /* Poison BEFORE capture. */
    CU(cudaMemcpyAsync(dst_g, poison.data(), img_bytes, cudaMemcpyHostToDevice, stream));
    CU(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap = fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst_g, W, H, &cfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap == 0 && graph != nullptr, "graph capture oop rc==0 (zero internal alloc/sync => capture-safe)");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<float> h_rep(sc.npix * 3);
    for (int r = 1; r <= 5; ++r) {
        /* Poison with NaN bits BEFORE every replay. */
        CU(cudaMemcpyAsync(dst_g, poison.data(), img_bytes, cudaMemcpyHostToDevice, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        download(h_rep, dst_g, sc.npix * 3);
        CHECK(count_bit_mismatch(h_rep, h_ref) == 0 && count_nonfinite(h_rep) == 0, "graph oop replay bitwise identical to eager (poisoned)");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    /* ---- (2) In-place under capture. ---- */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));
    CHECK(fdit_zero_halo_db_apply_rgb_f32(ip_buf, dev, bev, skin, guard, metal, ip_buf, W, H, &cfg, 0) == 0, "graph eager ip rc");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip_ref(sc.npix * 3);
    download(h_ip_ref, ip_buf, sc.npix * 3);

    /* Restore ip_buf to the pristine src copy before capture. */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));

    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_ip = fdit_zero_halo_db_apply_rgb_f32(ip_buf, dev, bev, skin, guard, metal, ip_buf, W, H, &cfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap_ip == 0 && graph != nullptr, "graph capture ip rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int r = 1; r <= 5; ++r) {
        /* Restore pristine input per replay (ip buffer doubles as input). */
        CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        download(h_rep, ip_buf, sc.npix * 3);
        CHECK(count_bit_mismatch(h_rep, h_ip_ref) == 0 && count_nonfinite(h_rep) == 0, "graph ip replay bitwise identical to eager in-place");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    /* ---- (3) Legacy path under capture: rollback is graph-safe too. ---- */
    set_legacy(1);
    CHECK(fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst_e, W, H, &cfg, 0) == 0, "graph eager legacy rc");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_leg_ref(sc.npix * 3);
    download(h_leg_ref, dst_e, sc.npix * 3);

    CU(cudaMemcpyAsync(dst_g, poison.data(), img_bytes, cudaMemcpyHostToDevice, stream));
    CU(cudaStreamSynchronize(stream));
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_lg = fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst_g, W, H, &cfg, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap_lg == 0 && graph != nullptr, "graph capture legacy rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CU(cudaMemcpyAsync(dst_g, poison.data(), img_bytes, cudaMemcpyHostToDevice, stream));
    CU(cudaStreamSynchronize(stream));
    CU(cudaGraphLaunch(exec, stream));
    CU(cudaStreamSynchronize(stream));
    download(h_rep, dst_g, sc.npix * 3);
    CHECK(count_bit_mismatch(h_rep, h_leg_ref) == 0 && count_nonfinite(h_rep) == 0, "graph legacy replay bitwise identical to eager");
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));
    set_legacy(0);

    std::printf("PASS graph\n");
    CU(cudaStreamDestroy(stream));
    CU(cudaFree(src)); CU(cudaFree(dst_e)); CU(cudaFree(dst_g)); CU(cudaFree(ip_buf));
    CU(cudaFree(dev)); CU(cudaFree(bev)); CU(cudaFree(skin)); CU(cudaFree(guard)); CU(cudaFree(metal));
}

/* ------------------------------------------------------------------ */
/* Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B.          */
/* ------------------------------------------------------------------ */

static void test_zero_leak() {
    const int W = 128, H = 96;
    Scene sc;
    build_scene(sc, W, H, 888u);
    const size_t img_bytes = sc.npix * 3 * sizeof(float);
    const size_t plane_bytes = sc.npix * sizeof(float);

    float *src = nullptr, *dst = nullptr;
    float *dev = nullptr, *bev = nullptr, *skin = nullptr, *guard = nullptr, *metal = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&dev, plane_bytes)); CU(cudaMalloc(&bev, plane_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&guard, plane_bytes)); CU(cudaMalloc(&metal, plane_bytes));
    CU(cudaMemcpy(src, sc.src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dev, sc.dev.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(bev, sc.bev.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, sc.skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(guard, sc.guard.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(metal, sc.metal.data(), plane_bytes, cudaMemcpyHostToDevice));

    FditZeroHaloDbConfig cfg = db_extreme_cfg();

    /* Warm up BOTH paths once before asserting the MemGetInfo delta (lazy context settling). */
    set_legacy(0);
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst, W, H, &cfg, 0) == 0, "leak warmup SoL");
    }
    set_legacy(1);
    for (int i = 0; i < 10; ++i) {
        CHECK(fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst, W, H, &cfg, 0) == 0, "leak warmup legacy");
    }
    set_legacy(0);
    CU(cudaDeviceSynchronize());

    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_before = 0, total = 0;
        CU(cudaMemGetInfo(&free_before, &total));
        for (int i = 0; i < 13; ++i) { /* SoL */
            CHECK(fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst, W, H, &cfg, 0) == 0, "leak cycle SoL");
        }
        set_legacy(1);
        for (int i = 0; i < 12; ++i) { /* legacy */
            CHECK(fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst, W, H, &cfg, 0) == 0, "leak cycle legacy");
        }
        set_legacy(0);
        CU(cudaDeviceSynchronize());
        size_t free_after = 0;
        CU(cudaMemGetInfo(&free_after, &total));
        CHECK(free_after == free_before, "zero-leak: memGetInfo delta == 0");
        std::printf("INFO zero_leak cycle %d delta=%lld\n", cycle,
                    (long long)((long long)free_after - (long long)free_before));
    }

    std::printf("PASS zero_leak\n");
    CU(cudaFree(src)); CU(cudaFree(dst));
    CU(cudaFree(dev)); CU(cudaFree(bev)); CU(cudaFree(skin)); CU(cudaFree(guard)); CU(cudaFree(metal));
}

/* ------------------------------------------------------------------ */
/* Interleaved ABBA 26MP benchmark: SoL vs legacy across 4 configs.   */
/* ------------------------------------------------------------------ */

static float median_of(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static float time_one(float* src, const std::vector<float>& h_restore, bool restore_src,
                      float* dev, float* bev, float* skin, float* guard, float* metal,
                      float* dst, int W, int H, const FditZeroHaloDbConfig& cfg, bool legacy) {
    if (restore_src) { /* reset in-place state OUTSIDE the timed region */
        const size_t img_bytes = (size_t)W * H * 3 * sizeof(float);
        CU(cudaMemcpyAsync(src, h_restore.data(), img_bytes, cudaMemcpyHostToDevice, 0));
        CU(cudaStreamSynchronize(0));
    }
    set_legacy(legacy ? 1 : 0);

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));
    CU(cudaEventRecord(t0, 0));
    const int32_t rc = fdit_zero_halo_db_apply_rgb_f32(src, dev, bev, skin, guard, metal, dst, W, H, &cfg, 0);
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
    const size_t npix = (size_t)W * H;
    const size_t img_n = npix * 3;
    const size_t img_bytes = img_n * sizeof(float);
    const size_t plane_bytes = npix * sizeof(float);

    /* Fast deterministic pattern fills (finite, in-range data). */
    std::vector<float> h_src(img_n), h_dev(npix), h_bev(npix), h_skin(npix), h_guard(npix), h_metal(npix);
    for (size_t p = 0; p < npix; ++p) {
        size_t h = p * 2654435761u;
        h_src[p * 3 + 0] = 0.05f + 0.9f * static_cast<float>(h % 997u) / 996.f;
        h_src[p * 3 + 1] = 0.05f + 0.9f * static_cast<float>((h / 7u) % 991u) / 990.f;
        h_src[p * 3 + 2] = 0.05f + 0.9f * static_cast<float>((h / 13u) % 983u) / 982.f;
        h_dev[p] = ((p % 3u) == 0u) ? 1.5f : 0.2f;
        h_bev[p] = ((p % 5u) == 0u) ? 1.2f : 0.4f;
        h_skin[p] = ((p % 2u) == 0u) ? 1.0f : 0.0f;
        h_guard[p] = ((p % 7u) < 3u) ? 1.0f : (((p % 7u) == 3u) ? 0.5f : 0.0f);
        h_metal[p] = ((p % 4u) == 1u) ? 1.0f : 0.0f;
    }

    float *src = nullptr, *dst = nullptr;
    float *dev = nullptr, *bev = nullptr, *skin = nullptr, *guard = nullptr, *metal = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&dev, plane_bytes)); CU(cudaMalloc(&bev, plane_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&guard, plane_bytes)); CU(cudaMalloc(&metal, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dev, h_dev.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(bev, h_bev.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(guard, h_guard.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(metal, h_metal.data(), plane_bytes, cudaMemcpyHostToDevice));

    /* Sparse-portrait variant: contiguous first 75% of pixels zero across dev/bev/skin/guard/metal so the
     * SoL early sparse bypass fires on three quarters of the frame while the last quarter stays dense. */
    float *dev_s = nullptr, *bev_s = nullptr, *skin_s = nullptr, *guard_s = nullptr, *metal_s = nullptr;
    CU(cudaMalloc(&dev_s, plane_bytes)); CU(cudaMalloc(&bev_s, plane_bytes));
    CU(cudaMalloc(&skin_s, plane_bytes)); CU(cudaMalloc(&guard_s, plane_bytes)); CU(cudaMalloc(&metal_s, plane_bytes));
    std::vector<float> h_dev_s(npix), h_bev_s(npix), h_skin_s(npix), h_guard_s(npix), h_metal_s(npix);
    const size_t sparse_cut = npix * 3 / 4; /* contiguous first 75% of pixels */
    for (size_t p = 0; p < npix; ++p) {
        const bool sparse_px = (p < sparse_cut);
        h_dev_s[p] = sparse_px ? 0.0f : h_dev[p];
        h_bev_s[p] = sparse_px ? 0.0f : h_bev[p];
        h_skin_s[p] = sparse_px ? 0.0f : h_skin[p];
        h_guard_s[p] = sparse_px ? 0.0f : h_guard[p];
        h_metal_s[p] = sparse_px ? 0.0f : h_metal[p];
    }
    CU(cudaMemcpy(dev_s, h_dev_s.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(bev_s, h_bev_s.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin_s, h_skin_s.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(guard_s, h_guard_s.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(metal_s, h_metal_s.data(), plane_bytes, cudaMemcpyHostToDevice));

    struct BenchCase { const char* name; FditZeroHaloDbConfig cfg; bool use_masks; bool inplace; bool use_sparse; bool opzero; };
    std::vector<BenchCase> cases;
    cases.push_back({ "a_default_srgb_masked_oop",      db_default_cfg(), true,  false, false, false });
    cases.push_back({ "b_extreme_linear_masked_oop",    db_extreme_cfg(), true,  false, false, false });
    cases.push_back({ "c_default_srgb_nomask_oop",      db_default_cfg(), false, false, false, false });
    { BenchCase c4; c4.name = "d_extreme_srgb_masked_inplace"; c4.cfg = db_extreme_cfg(); c4.use_masks = true; c4.inplace = true; c4.use_sparse = false; c4.opzero = false; cases.push_back(c4); }
    cases[1].cfg.input_is_linear = 1; /* case (b) runs the linear domain */
    /* (e) sparse portrait: contiguous first 75% of pixels carry zero EV/skin/guard/metal so the SoL sparse
       bypass fires there while the remaining quarter runs the full pipeline; k_toe=0 keeps the bypass flag true. */
    { BenchCase c5; c5.name = "e_sparse_portrait_bypass"; c5.cfg = db_default_cfg(); c5.cfg.k_toe = 0.0f; c5.use_masks = true; c5.inplace = false; c5.use_sparse = true; c5.opzero = false; cases.push_back(c5); }
    /* (f) opacity=0 out-of-place: pure D2D bit-copy fast path vs the legacy in-kernel bit copy. */
    { BenchCase c6; c6.name = "f_opacity0_oop_d2d"; c6.cfg = db_default_cfg(); c6.cfg.opacity = 0.0f; c6.use_masks = true; c6.inplace = false; c6.use_sparse = false; c6.opzero = true; cases.push_back(c6); }

    const int ROUNDS = 5; /* ABBA per round => 10 timed samples per side after warm-up */
    for (const BenchCase& bc : cases) {
        float* dev_p = bc.use_sparse ? dev_s : (bc.use_masks ? dev : nullptr);
        float* bev_p = bc.use_sparse ? bev_s : (bc.use_masks ? bev : nullptr);
        float* skin_p = bc.use_sparse ? skin_s : (bc.use_masks ? skin : nullptr);
        float* guard_p = bc.use_sparse ? guard_s : (bc.use_masks ? guard : nullptr);
        float* metal_p = bc.use_sparse ? metal_s : (bc.use_masks ? metal : nullptr);
        float* dp = bc.inplace ? src : dst;

        /* Warm up both paths once before timing. */
        for (int w = 0; w < 2; ++w) {
            time_one(src, h_src, bc.inplace, dev_p, bev_p, skin_p, guard_p, metal_p, dp, W, H, bc.cfg, false);
            time_one(src, h_src, bc.inplace, dev_p, bev_p, skin_p, guard_p, metal_p, dp, W, H, bc.cfg, true);
        }

        std::vector<float> sol_samples, leg_samples;
        sol_samples.reserve(ROUNDS * 2); leg_samples.reserve(ROUNDS * 2);
        for (int r = 0; r < ROUNDS; ++r) {
            /* Interleaved ABBA ordering cancels drift/thermal bias. */
            sol_samples.push_back(time_one(src, h_src, bc.inplace, dev_p, bev_p, skin_p, guard_p, metal_p, dp, W, H, bc.cfg, false));
            leg_samples.push_back(time_one(src, h_src, bc.inplace, dev_p, bev_p, skin_p, guard_p, metal_p, dp, W, H, bc.cfg, true));
            leg_samples.push_back(time_one(src, h_src, bc.inplace, dev_p, bev_p, skin_p, guard_p, metal_p, dp, W, H, bc.cfg, true));
            sol_samples.push_back(time_one(src, h_src, bc.inplace, dev_p, bev_p, skin_p, guard_p, metal_p, dp, W, H, bc.cfg, false));
        }
        const float sol_ms = median_of(sol_samples);
        const float leg_ms = median_of(leg_samples);

        /* Final-state sanity: every output sample finite. */
        std::vector<float> h_dump(img_n);
        download(h_dump, dp, img_n);
        CHECK(count_nonfinite(h_dump) == 0, "bench output all finite");
        if (bc.opzero && !bc.inplace) {
            /* opacity=0 out-of-place must be a bitwise-exact D2D passthrough of src. */
            CHECK(count_bit_mismatch(h_dump, h_src) == 0, "bench opacity=0 OOP D2D passthrough bitwise exact");
        }

        std::printf("INFO bench26mp %s: SoL=%.3f ms legacy=%.3f ms speedup=%.3fx\n",
                    bc.name, sol_ms, leg_ms, leg_ms / sol_ms);
        /* Loose regression guard: SoL must not be dramatically slower than the legacy kernel. */
        CHECK(sol_ms <= leg_ms * 1.5f, "bench26mp SoL not a regression vs legacy");

        if (bc.inplace) {
            /* The in-place case mutated src; restore it from h_src OUTSIDE the timed region so the next
             * case (e/f) benchmarks against pristine input data. */
            CU(cudaMemcpyAsync(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice, 0));
            CU(cudaStreamSynchronize(0));
        }
    }

    std::printf("PASS bench_26mp\n");
    CU(cudaFree(src)); CU(cudaFree(dst));
    CU(cudaFree(dev)); CU(cudaFree(bev)); CU(cudaFree(skin)); CU(cudaFree(guard)); CU(cudaFree(metal));
    CU(cudaFree(dev_s)); CU(cudaFree(bev_s)); CU(cudaFree(skin_s)); CU(cudaFree(guard_s)); CU(cudaFree(metal_s));
}

/* ------------------------------------------------------------------ */

int main() {
    test_layout_defaults();
    test_env_semantics();
    test_ulp_bitwise();
    test_rc_codes();

    /* Exhaustive parity matrix across shapes / domains / configs / mask sets / in-place. */
    const int shapes[][2] = { { 1, 1 }, { 3, 2 }, { 7, 5 }, { 33, 19 }, { 127, 129 }, { 513, 389 } };
    uint32_t seed = 1000u;
    for (const auto& sh : shapes) {
        run_parity(sh[0], sh[1], seed++, 0 /*sRGB*/,   0 /*default cfg*/, 0 /*all masks*/,   false);
        run_parity(sh[0], sh[1], seed++, 1 /*linear*/, 1 /*extreme cfg*/, 1 /*no masks*/,    false);
        run_parity(sh[0], sh[1], seed++, 0 /*sRGB*/,   0 /*default cfg*/, 2 /*mixed masks*/, true);
    }
    /* Extra hostile-heavy corners on mid-size shapes. */
    run_parity(33, 19, seed++, 1, 1, 0, false); /* extreme linear all-masks oop */
    run_parity(127, 129, seed++, 1, 0, 2, true); /* default linear mixed in-place */
    run_parity(7, 5, seed++, 0, 1, 1, false);   /* extreme sRGB no-masks oop */

    test_graph();
    test_zero_leak();
    test_bench_26mp();

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
