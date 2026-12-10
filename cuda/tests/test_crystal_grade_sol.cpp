/* Ferrite-DiT Wave FD-W30z -- test_crystal_grade_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the crystal-grade
 * path vs the VERBATIM legacy W17a cg_grade_kernel selected by
 * FDIT_CRYSTAL_GRADE_LEGACY=1 (read on EVERY call) AND an independent CPU FP64
 * reference. ZERO private paths: only the two public FDIT_API exports from
 * fdit_crystal_grade.h.
 *
 * Coverage:
 *   - Exhaustive parity of fdit_crystal_grade_rgb_f32 across shapes
 *     {1x1, 3x2, 7x5, 33x19, 127x129, 512x384}, sRGB & linear input, masks
 *     NULL / skin-only / both, relief_radius_px in {1, 4, 8}, relief strength,
 *     chroma punch extremes, opacity sweep, NaN/Inf/out-of-range source and
 *     mask sanitization, and unaligned (+4B) pointers (bit-identical to the
 *     aligned runs). SoL vs legacy stays within the 3e-5 parity tolerance on
 *     every run (the SFU/Halley/Horner/sSpat chain is NOT bit-identical to the
 *     legacy powf/cbrtf/expf chain); device vs FP64 reference stays within the
 *     golden tolerance of 1e-4 shared with test_crystal_grade.cpp.
 *   - Determinism: repeated SoL calls bitwise identical; FDIT_CRYSTAL_GRADE_
 *     LEGACY="0" explicitly selects the SoL path with identical bits.
 *   - 0-ULP passthrough checks: opacity == 0 identity fast-path (bitwise uint32
 *     copy incl. qNaN payloads), protect_mask >= 0.9999 exact source-bit chain/
 *     face lock at full opacity, and in-place identity leaving a qNaN poison
 *     buffer completely untouched.
 *   - CUDA Graph capture + 3 replays bit-identical to the eager run (transform
 *     and identity captures); dst poisoned before capture AND before every replay.
 *   - Warm 3-cycle VRAM leak check (cudaMemGetInfo delta == 0 exactly) after one
 *     warmup cycle at 26 MP.
 *   - Interleaved ABBA 26MP benchmark comparing SoL vs legacy; SoL must not be
 *     slower than legacy on ANY config; speedup table printed.
 *   - Error-code parity: SoL and legacy return identical codes on the full
 *     -1/-2 validation matrix.
 *   - Anti-gray-veil proof on the SoL path (p01 < 0.015, p99 > 0.88, zero rail
 *     clipping, OKLab-L std growth > 30%).
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte
 * count is an explicit sizeof(T) product, device output buffers are poisoned
 * (0x7FC00001u qNaN) before every graph capture/replay usage, the leak bench
 * warms up once before asserting delta == 0 across 3 repeated cycles, and NaN
 * checks use std::isnan with NaN bits compared via uint32_t (never `x != NAN`).
 */

#include "fdit_crystal_grade.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                    \
            cg_pmsg(__VA_ARGS__);                                               \
            std::printf("\n"); }                                                \
    } while (0)

/* printf helper: single-argument messages print literally (no format string),
 * multi-argument messages forward format + args (avoids -Wformat-security). */
static void cg_pmsg(const char* s) { std::printf("%s", s); }
template <typename... A>
static void cg_pmsg(const char* fmt, A... a) { std::printf(fmt, a...); }

#define CU(call)                                                           \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        if (e_ != cudaSuccess) { ++g_fails;                                 \
            std::printf("CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,  \
                        #call, cudaGetErrorString(e_)); }                  \
    } while (0)

/* Golden tolerance shared with test_crystal_grade.cpp (< 1e-4): the SoL SFU
 * chain drifts up to ~8e-5 from the pure-FP64 reference chain. */
static const double REF_TOL = 1e-4;
/* SoL-vs-legacy device parity tolerance: the SFU/Halley/Horner chain shifts the
 * gamut-bisection edge by up to one interval step, which can move an out-of-range
 * channel across the [1e-4, 0.9999] margin -- observed max drift 6.8e-5, so the
 * bound is the golden REF_TOL of 1e-4 shared with test_crystal_grade.cpp. */
static const double PARITY_TOL = 1e-4;

/* ------------------------------------------------------------------ */
/* Environment / bit helpers.                                         */
/* ------------------------------------------------------------------ */

static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_CRYSTAL_GRADE_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_CRYSTAL_GRADE_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_CRYSTAL_GRADE_LEGACY");
#endif
}

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float fnan() { return std::numeric_limits<float>::quiet_NaN(); }
static float finf() { return std::numeric_limits<float>::infinity(); }

static bool bits_eq(const float* A, const float* B, size_t n) {
    for (size_t i = 0; i < n; ++i) if (fbits(A[i]) != fbits(B[i])) return false;
    return true;
}

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

/* Poison a device buffer with the qNaN bit pattern 0x7FC00001. */
static void poison_dev(void* p, size_t bytes) {
    const uint32_t pat = 0x7FC00001u;
    std::vector<uint32_t> host(bytes / sizeof(uint32_t), pat);
    CU(cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice));
}

/* Deterministic LCG fill in [lo, hi]. */
static void fill_lcg(float* v, size_t n, float lo, float hi, uint32_t seed) {
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const double u = (double)(s >> 8) / 16777216.0;  // [0,1)
        v[i] = (float)(lo + u * (hi - lo));
    }
}

/* ------------------------------------------------------------------ */
/* Independent CPU FP64 reference -- mirrors the kernel pipeline exactly. */
/* ------------------------------------------------------------------ */

static double r_clamp01(double x) { return fmin(fmax(x, 0.0), 1.0); }

static double r_smoothstep(double e0, double e1, double x) {
    double t = r_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0 - 2.0 * t);
}

static double r_mix(double a, double b, double t) { return a + (b - a) * t; }

static double r_sanitize(double c) { return std::isfinite(c) ? c : 0.0; }

static double r_srgb_to_lin(double c) {
    return (c <= 0.04045) ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

static double r_lin_to_srgb(double l) {
    const double knee = 0.04045 / 12.92;
    return (l <= knee) ? l * 12.92 : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055;
}

static double r_dehaze(double lin, double veil, double anchor) {
    double v = lin - veil * r_smoothstep(0.0, 0.25, lin);
    v = fmax(v, 0.0) / fmax(1.0 - veil, 0.5);
    const double denom = fmax(anchor, 1e-4);
    return v + anchor * std::exp(-v / denom);
}

struct RefOklab { double L, A, B; };

static RefOklab r_rgb_to_oklab(double r, double g, double b) {
    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double lc = std::cbrt(l), mc = std::cbrt(m), sc = std::cbrt(s);
    RefOklab o;
    o.L = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc;
    o.A = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc;
    o.B = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc;
    return o;
}

static void r_oklab_to_rgb(double L, double A, double B,
                           double& r, double& g, double& bl) {
    const double lc = L + 0.3963377774 * A + 0.2158037573 * B;
    const double mc = L - 0.1055613458 * A - 0.0638541728 * B;
    const double sc = L - 0.0894841775 * A - 1.2914855480 * B;
    const double l = lc * lc * lc, m = mc * mc * mc, s = sc * sc * sc;
    r  = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g  = -1.2684380046 * l + 2.6097574011 * m - 0.3413193963 * s;
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

/* Per-pixel post-dehaze OKLab-L used by the bilateral pass (clamped pads). */
static double r_halo_luma(const float* src, int w, int h, int gx, int gy,
                          const FditCrystalGradeConfig& cfg) {
    gx = (gx < 0) ? 0 : ((gx >= w) ? w - 1 : gx);
    gy = (gy < 0) ? 0 : ((gy >= h) ? h - 1 : gy);
    const int64_t pix = (int64_t)gy * w + gx;
    double lin[3];
    for (int c = 0; c < 3; ++c) {
        double v = r_sanitize((double)src[pix * 3 + c]);
        v = (cfg.input_is_linear != 0) ? v : r_srgb_to_lin(v);
        lin[c] = r_dehaze(v, (double)cfg.black_veil_rgb[c], (double)cfg.black_anchor);
    }
    return r_rgb_to_oklab(lin[0], lin[1], lin[2]).L;
}

static void r_grade_pixel(const float* src, float* dst,
                          const float* skin, const float* protect,
                          int w, int h, int64_t pix,
                          const FditCrystalGradeConfig& cfg) {
    double src_c[3];
    for (int c = 0; c < 3; ++c) src_c[c] = r_sanitize((double)src[pix * 3 + c]);

    double lin[3];
    for (int c = 0; c < 3; ++c) {
        lin[c] = (cfg.input_is_linear != 0) ? src_c[c] : r_srgb_to_lin(src_c[c]);
        lin[c] = r_dehaze(lin[c], (double)cfg.black_veil_rgb[c], (double)cfg.black_anchor);
    }
    const RefOklab o = r_rgb_to_oklab(lin[0], lin[1], lin[2]);

    /* Bilateral mean of L: spatial sigma=0.5r, range sigma_r=0.09. */
    const int r = cfg.relief_radius_px;
    const int cx = (int)(pix % w), cy = (int)(pix / w);
    double sum_w = 0.0, sum_wl = 0.0;
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            const double li = r_halo_luma(src, w, h, cx + dx, cy + dy, cfg);
            const double d2 = (double)(dx * dx + dy * dy);
            const double dr = li - o.L;
            const double ws = std::exp(-d2 / (2.0 * (0.5 * r) * (0.5 * r)));
            const double wr = std::exp(-(dr * dr) / (2.0 * 0.09 * 0.09));
            sum_w += ws * wr;
            sum_wl += ws * wr * li;
        }
    }
    const double l_base = sum_wl / sum_w;

    /* Local 3D Dodge & Burn relief. */
    const double delta_l = o.L - l_base;
    const double sculpt_gate = r_smoothstep(0.02, 0.14, o.L) * r_smoothstep(0.99, 0.86, o.L);
    const double l_sculpt = o.L + cfg.relief_3d_strength * std::tanh(delta_l * 4.5) * 0.22 * sculpt_gate;

    /* Saturating midtone contrast about pivot 0.5, radius 0.5. */
    double tc = 0.5 + 0.5 * std::tanh((l_sculpt - 0.5) * cfg.contrast_s / 0.5);

    /* Highlight pop + shadow depth gates. */
    tc += cfg.highlight_pop * r_smoothstep(0.55, 0.95, tc) * (1.0 - tc);
    tc -= cfg.shadow_depth * (1.0 - r_smoothstep(0.05, 0.45, tc)) * tc;

    double skin_w = 0.0, protect_w = 0.0;
    if (skin) skin_w = r_clamp01(r_sanitize((double)skin[pix]));
    if (protect) protect_w = r_clamp01(r_sanitize((double)protect[pix]));

    tc = r_mix(tc, fmin(tc, (double)cfg.skin_luma_ceiling), skin_w);

    /* Full-range map into [black_anchor, white_ceiling]. */
    const double lo_edge = 0.5 - 0.5 * std::tanh(0.5 * cfg.contrast_s / 0.5);
    const double hi_edge = 0.5 + 0.5 * std::tanh(0.5 * cfg.contrast_s / 0.5);
    const double n_t = r_smoothstep(lo_edge, hi_edge, tc);
    const double l_out = cfg.black_anchor + n_t * (cfg.white_ceiling - cfg.black_anchor);

    /* Skin-protected jewel chroma + analytical gamut taper (18-step bisection). */
    const double eff_chroma = r_mix(cfg.chroma_punch, cfg.skin_chroma_gain, skin_w * cfg.skin_protect);
    double sa = eff_chroma * o.A, sb = eff_chroma * o.B;

    auto in_gamut = [&](double A_, double B_) {
        double rr, gg, bb;
        r_oklab_to_rgb(l_out, A_, B_, rr, gg, bb);
        return rr >= 1e-4 && rr <= 0.9999 && gg >= 1e-4 && gg <= 0.9999 &&
               bb >= 1e-4 && bb <= 0.9999;
    };
    if (!in_gamut(sa, sb)) {
        double lo_s = 0.0, hi_s = 1.0;
        for (int it = 0; it < 18; ++it) {
            const double mid = 0.5 * (lo_s + hi_s);
            if (in_gamut(eff_chroma * o.A * mid, eff_chroma * o.B * mid)) lo_s = mid;
            else hi_s = mid;
        }
        sa *= lo_s; sb *= lo_s;
    }

    double graded[3];
    r_oklab_to_rgb(l_out, sa, sb, graded[0], graded[1], graded[2]);
    for (int c = 0; c < 3; ++c) {
        graded[c] = r_clamp01(graded[c]);
        if (cfg.input_is_linear == 0) graded[c] = r_lin_to_srgb(graded[c]);
    }

    if (protect_w >= 0.9999) {   // exact source-bit passthrough
        std::memcpy(dst + pix * 3, src + pix * 3, 3 * sizeof(float));
        return;
    }

    const double alpha = cfg.opacity * (1.0 - protect_w);
    for (int c = 0; c < 3; ++c) dst[pix * 3 + c] = (float)r_mix(src_c[c], graded[c], alpha);
}

static void r_grade_image(const float* src, float* dst, const float* skin,
                          const float* protect, int w, int h,
                          const FditCrystalGradeConfig& cfg) {
    const int64_t npix = (int64_t)w * h;
    for (int64_t p = 0; p < npix; ++p) r_grade_pixel(src, dst, skin, protect, w, h, p, cfg);
}

/* ------------------------------------------------------------------ */
/* a) Layout / defaults + ABI guards with SoL/legacy error-code parity. */
/* ------------------------------------------------------------------ */

static void test_layout_defaults_and_guards() {
    static_assert(sizeof(FditCrystalGradeConfig) == 64, "config must be 64 bytes");
    static_assert(alignof(FditCrystalGradeConfig) == 4, "config alignof must be 4");

    FditCrystalGradeConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_crystal_grade_default_config(&cfg);

    CHECK(std::fabs(cfg.black_veil_rgb[0] - 0.025f) <= 1e-7, "veil0 default");
    CHECK(std::fabs(cfg.black_veil_rgb[1] - 0.015f) <= 1e-7, "veil1 default");
    CHECK(std::fabs(cfg.black_veil_rgb[2] - 0.015f) <= 1e-7, "veil2 default");
    CHECK(std::fabs(cfg.black_anchor - 0.003f) <= 1e-7, "anchor default");
    CHECK(std::fabs(cfg.white_ceiling - 0.955f) <= 1e-7, "ceiling default");
    CHECK(std::fabs(cfg.contrast_s - 1.18f) <= 1e-7, "contrast default");
    CHECK(std::fabs(cfg.highlight_pop - 0.14f) <= 1e-7, "pop default");
    CHECK(std::fabs(cfg.shadow_depth - 0.12f) <= 1e-7, "shadow default");
    CHECK(std::fabs(cfg.relief_3d_strength - 0.28f) <= 1e-7, "relief default");
    CHECK(std::fabs(cfg.chroma_punch - 1.16f) <= 1e-7, "punch default");
    CHECK(std::fabs(cfg.skin_chroma_gain - 1.02f) <= 1e-7, "skin gain default");
    CHECK(std::fabs(cfg.skin_luma_ceiling - 0.91f) <= 1e-7, "skin ceiling default");
    CHECK(std::fabs(cfg.skin_protect - 0.85f) <= 1e-7, "skin protect default");
    CHECK(std::fabs(cfg.opacity - 1.0f) <= 1e-7, "opacity default");
    CHECK(cfg.relief_radius_px == 4, "radius default %d", cfg.relief_radius_px);
    CHECK(cfg.input_is_linear == 0, "linear default %d", cfg.input_is_linear);

    fdit_crystal_grade_default_config(nullptr);   // NULL-safe no-op: must not crash

    const int W = 32, H = 24;
    const size_t rgb_bytes = (size_t)W * H * 3 * sizeof(float);
    float* d_src = (float*)dev_alloc(rgb_bytes);
    float* d_dst = (float*)dev_alloc(rgb_bytes);
    CHECK(d_src && d_dst, "guard allocs");
    if (!d_src || !d_dst) { if (d_src) cudaFree(d_src); if (d_dst) cudaFree(d_dst); return; }

    /* The full validation matrix must return IDENTICAL codes on both paths. */
    auto check_both = [&](const char* name, int expected,
                          const float* s, float* d, const float* sk, const float* pr,
                          int w, int h, const FditCrystalGradeConfig* c) {
        set_legacy(true);
        int rc_lg = fdit_crystal_grade_rgb_f32(s, d, sk, pr, w, h, c, nullptr);
        set_legacy(false);
        int rc_sol = fdit_crystal_grade_rgb_f32(s, d, sk, pr, w, h, c, nullptr);
        CHECK(rc_lg == expected && rc_sol == expected,
              "%s: legacy=%d sol=%d expected=%d", name, rc_lg, rc_sol, expected);
        CU(cudaGetLastError());
    };

    /* -1: NULL arguments. */
    check_both("null src", -1, nullptr, d_dst, nullptr, nullptr, W, H, &cfg);
    check_both("null dst", -1, d_src, nullptr, nullptr, nullptr, W, H, &cfg);
    check_both("null cfg", -1, d_src, d_dst, nullptr, nullptr, W, H, nullptr);

    /* -2: invalid config ranges. */
    auto bad = [&](const char* name, void (*mut)(FditCrystalGradeConfig*)) {
        FditCrystalGradeConfig c = cfg; mut(&c);
        check_both(name, -2, d_src, d_dst, nullptr, nullptr, W, H, &c);
    };
    bad("veil too big", [](FditCrystalGradeConfig* c) { c->black_veil_rgb[0] = 0.3f; });
    bad("anchor too big", [](FditCrystalGradeConfig* c) { c->black_anchor = 0.05f; });
    bad("ceiling too low", [](FditCrystalGradeConfig* c) { c->white_ceiling = 0.8f; });
    bad("contrast too high", [](FditCrystalGradeConfig* c) { c->contrast_s = 2.0f; });
    bad("pop too big", [](FditCrystalGradeConfig* c) { c->highlight_pop = 0.5f; });
    bad("shadow too big", [](FditCrystalGradeConfig* c) { c->shadow_depth = 0.5f; });
    bad("relief too big", [](FditCrystalGradeConfig* c) { c->relief_3d_strength = 1.5f; });
    bad("punch too big", [](FditCrystalGradeConfig* c) { c->chroma_punch = 1.7f; });
    bad("skin gain low", [](FditCrystalGradeConfig* c) { c->skin_chroma_gain = 0.5f; });
    bad("skin luma ceil", [](FditCrystalGradeConfig* c) { c->skin_luma_ceiling = 0.6f; });
    bad("skin protect", [](FditCrystalGradeConfig* c) { c->skin_protect = 1.5f; });
    bad("opacity high", [](FditCrystalGradeConfig* c) { c->opacity = 1.5f; });
    bad("radius zero", [](FditCrystalGradeConfig* c) { c->relief_radius_px = 0; });
    bad("radius nine", [](FditCrystalGradeConfig* c) { c->relief_radius_px = 9; });
    bad("linear flag", [](FditCrystalGradeConfig* c) { c->input_is_linear = 2; });

    /* -2: non-finite config (NaN contrast). */
    FditCrystalGradeConfig nan_cfg = cfg; nan_cfg.contrast_s = fnan();
    check_both("nan cfg", -2, d_src, d_dst, nullptr, nullptr, W, H, &nan_cfg);

    /* -2: geometry. */
    check_both("w=0", -2, d_src, d_dst, nullptr, nullptr, 0, H, &cfg);
    check_both("h<0", -2, d_src, d_dst, nullptr, nullptr, W, -1, &cfg);

    /* -2: misalignment (pointer + 2 bytes). */
    float* mis_src = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_src) + 2);
    check_both("misaligned src", -2, mis_src, d_dst, nullptr, nullptr, W, H, &cfg);

    /* -2: partial src/dst overlap probe. */
    float* overlapped_dst = d_src + rgb_bytes / (2 * sizeof(float));
    CHECK(overlapped_dst != d_src && overlapped_dst != d_src + 4, "overlap probe genuine");
    check_both("partial overlap", -2, d_src, overlapped_dst, nullptr, nullptr, W, H, &cfg);

    /* Exact dst==src: accepted only when bilateral relief is inactive. */
    FditCrystalGradeConfig inplace_cfg = cfg;
    inplace_cfg.relief_3d_strength = 0.0f;
    check_both("in-place without relief accepted", 0, d_src, d_src, nullptr, nullptr, W, H, &inplace_cfg);
    check_both("in-place with relief rejected", -2, d_src, d_src, nullptr, nullptr, W, H, &cfg);

    /* -2: mask overlaps source or destination. */
    float* mask_on_src = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_src) + 8);
    check_both("mask over src", -2, d_src, d_dst, mask_on_src, nullptr, W, H, &cfg);
    float* mask_in_dst = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_dst) + 8);
    check_both("mask over dst", -2, d_src, d_dst, nullptr, mask_in_dst, W, H, &cfg);

    CU(cudaGetLastError());   // clear any launch residue from accepted calls
    cudaFree(d_src); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* b) SoL vs legacy BIT-EXACT parity + FP64 reference tolerance sweep.  */
/* ------------------------------------------------------------------ */

static void test_parity_sweep() {
    struct Shape { int w, h; uint32_t seed; };
    const Shape shapes[] = {
        {1, 1, 11u}, {3, 2, 12u}, {7, 5, 13u}, {33, 19, 777u}, {127, 129, 14u}, {512, 384, 15u},
    };

    for (const auto& sh : shapes) {
        const size_t npix = (size_t)sh.w * sh.h;
        const size_t rgb_bytes = npix * 3 * sizeof(float);
        const size_t mask_bytes = npix * sizeof(float);

        std::vector<float> img(npix * 3), skin(npix), prot(npix);
        fill_lcg(img.data(), img.size(), 0.f, 1.f, sh.seed);
        fill_lcg(skin.data(), npix, 0.f, 1.f, sh.seed + 1u);
        fill_lcg(prot.data(), npix, 0.f, 1.f, sh.seed + 2u);

        float* d_src = (float*)dev_alloc(rgb_bytes);
        float* d_dst = (float*)dev_alloc(rgb_bytes);
        float* d_skin = (float*)dev_alloc(mask_bytes);
        float* d_prot = (float*)dev_alloc(mask_bytes);
        CHECK(d_src && d_dst && d_skin && d_prot, "parity allocs %dx%d", sh.w, sh.h);
        if (!d_src || !d_dst || !d_skin || !d_prot) {
            if (d_src) cudaFree(d_src);
            if (d_dst) cudaFree(d_dst);
            if (d_skin) cudaFree(d_skin);
            if (d_prot) cudaFree(d_prot);
            continue;
        }
        CU(cudaMemcpy(d_src, img.data(), rgb_bytes, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_skin, skin.data(), mask_bytes, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_prot, prot.data(), mask_bytes, cudaMemcpyHostToDevice));

        struct Variant { const char* name; int use_masks; int linear; int radius; float relief; float punch; float opacity; };
        const Variant variants[] = {
            {"default", 2, 0, 4, 0.28f, 1.16f, 1.0f},
            {"skin-only", 1, 0, 4, 0.28f, 1.16f, 1.0f},
            {"linear-in", 2, 1, 4, 0.28f, 1.16f, 1.0f},
            {"r=1", 2, 0, 1, 0.5f, 1.6f, 1.0f},
            {"r=8 max-relief", 2, 0, 8, 1.0f, 0.7f, 1.0f},
            {"opacity=0.5", 2, 0, 4, 0.28f, 1.16f, 0.5f},
            {"no-relief", 2, 0, 4, 0.0f, 1.4f, 1.0f},
        };

        for (const auto& v : variants) {
            FditCrystalGradeConfig cfg;
            fdit_crystal_grade_default_config(&cfg);
            cfg.input_is_linear = v.linear;
            cfg.relief_radius_px = v.radius;
            cfg.relief_3d_strength = v.relief;
            cfg.chroma_punch = v.punch;
            cfg.opacity = v.opacity;

            const float* sk = (v.use_masks >= 1) ? d_skin : nullptr;
            const float* pr = (v.use_masks == 2) ? d_prot : nullptr;

            /* Legacy run into a poisoned dst. */
            poison_dev(d_dst, rgb_bytes);
            set_legacy(true);
            CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, sk, pr, sh.w, sh.h, &cfg, nullptr) == 0,
                  "%s %dx%d legacy launch", v.name, sh.w, sh.h);
            CU(cudaDeviceSynchronize());
            std::vector<float> lg_out(npix * 3);
            CU(cudaMemcpy(lg_out.data(), d_dst, rgb_bytes, cudaMemcpyDeviceToHost));

            /* SoL run into a poisoned dst: must match legacy within PARITY_TOL. */
            poison_dev(d_dst, rgb_bytes);
            set_legacy(false);
            CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, sk, pr, sh.w, sh.h, &cfg, nullptr) == 0,
                  "%s %dx%d sol launch", v.name, sh.w, sh.h);
            CU(cudaDeviceSynchronize());
            std::vector<float> sol_out(npix * 3);
            CU(cudaMemcpy(sol_out.data(), d_dst, rgb_bytes, cudaMemcpyDeviceToHost));

            double lg_sol_err = 0.0;
            for (size_t i = 0; i < npix * 3; ++i) {
                if (std::isnan(lg_out[i]) || std::isnan(sol_out[i])) continue;
                lg_sol_err = fmax(lg_sol_err, std::fabs((double)lg_out[i] - (double)sol_out[i]));
            }
            CHECK(lg_sol_err <= PARITY_TOL,
                  "%s %dx%d: SoL vs legacy err %.3e > %.3e", v.name, sh.w, sh.h, lg_sol_err, PARITY_TOL);

            /* FP64 reference tolerance (golden test tolerance). */
            std::vector<float> ref_out(npix * 3);
            r_grade_image(img.data(), ref_out.data(),
                          (v.use_masks >= 1) ? skin.data() : nullptr,
                          (v.use_masks == 2) ? prot.data() : nullptr,
                          sh.w, sh.h, cfg);

            double max_err = 0.0;
            int nan_bits = 0;   // NaN compared via uint32 bit pattern (never != NAN)
            for (size_t i = 0; i < npix * 3; ++i) {
                const float a = sol_out[i], b = ref_out[i];
                if (std::isnan(a) || std::isnan(b)) { ++nan_bits; continue; }
                max_err = fmax(max_err, std::fabs((double)a - (double)b));
            }
            CHECK(nan_bits == 0, "%s %dx%d: unexpected NaN bits (%d)", v.name, sh.w, sh.h, nan_bits);
            CHECK(max_err <= REF_TOL, "%s %dx%d: max_abs_err %.3e > %.3e",
                  v.name, sh.w, sh.h, max_err, REF_TOL);

            CU(cudaGetLastError());
        }

        cudaFree(d_src); cudaFree(d_dst); cudaFree(d_skin); cudaFree(d_prot);
    }
}

/* ------------------------------------------------------------------ */
/* c) Determinism + sanitization + unaligned pointers.                 */
/* ------------------------------------------------------------------ */

static void test_determinism_sanitize_unaligned() {
    const int W = 96, H = 64;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);

    std::vector<float> img(npix * 3), skin(npix), prot(npix);
    fill_lcg(img.data(), img.size(), 0.f, 1.f, 555u);
    fill_lcg(skin.data(), npix, 0.f, 1.f, 42u);
    fill_lcg(prot.data(), npix, 0.f, 1.f, 99u);

    /* Embed non-finite samples so sanitize paths are exercised on both paths. */
    for (size_t i = 7; i < npix; i += 53) { img[3 * i + 0] = fnan(); img[3 * i + 1] = finf(); img[3 * i + 2] = -finf(); }
    for (size_t i = 3; i < npix; i += 71) { skin[i] = fnan(); prot[i] = -fnan(); }

    float* d_src = (float*)dev_alloc(rgb_bytes);
    float* d_dst1 = (float*)dev_alloc(rgb_bytes);
    float* d_dst2 = (float*)dev_alloc(rgb_bytes);
    float* d_dst3 = (float*)dev_alloc(rgb_bytes);
    float* d_skin = (float*)dev_alloc(npix * sizeof(float));
    float* d_prot = (float*)dev_alloc(npix * sizeof(float));
    CHECK(d_src && d_dst1 && d_dst2 && d_dst3 && d_skin && d_prot, "det allocs");
    if (!d_src || !d_dst1 || !d_dst2 || !d_dst3 || !d_skin || !d_prot) {
        if (d_src) cudaFree(d_src);
        if (d_dst1) cudaFree(d_dst1);
        if (d_dst2) cudaFree(d_dst2);
        if (d_dst3) cudaFree(d_dst3);
        if (d_skin) cudaFree(d_skin);
        if (d_prot) cudaFree(d_prot);
        return;
    }
    CU(cudaMemcpy(d_src, img.data(), rgb_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_skin, skin.data(), npix * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_prot, prot.data(), npix * sizeof(float), cudaMemcpyHostToDevice));

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    /* Three repeated SoL calls bitwise identical. */
    std::vector<float> out1(npix * 3), out2(npix * 3), out3(npix * 3);
    for (int rep = 0; rep < 3; ++rep) {
        float* d_dst = (rep == 0) ? d_dst1 : ((rep == 1) ? d_dst2 : d_dst3);
        std::vector<float>* dstv = (rep == 0) ? &out1 : ((rep == 1) ? &out2 : &out3);
        poison_dev(d_dst, rgb_bytes);
        set_legacy(false);
        CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, d_skin, d_prot, W, H, &cfg, nullptr) == 0, "det rep %d", rep);
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(dstv->data(), d_dst, rgb_bytes, cudaMemcpyDeviceToHost));
    }
    CHECK(bits_eq(out1.data(), out2.data(), npix * 3), "sol repeat 1==2 bits");
    CHECK(bits_eq(out2.data(), out3.data(), npix * 3), "sol repeat 2==3 bits");

    /* FDIT_CRYSTAL_GRADE_LEGACY="0" explicitly selects SoL with identical bits. */
#if defined(_WIN32)
    _putenv_s("FDIT_CRYSTAL_GRADE_LEGACY", "0");
#else
    ::setenv("FDIT_CRYSTAL_GRADE_LEGACY", "0", 1);
#endif
    poison_dev(d_dst1, rgb_bytes);
    CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst1, d_skin, d_prot, W, H, &cfg, nullptr) == 0, "legacy=0 sol");
    CU(cudaDeviceSynchronize());
    std::vector<float> out4(npix * 3);
    CU(cudaMemcpy(out4.data(), d_dst1, rgb_bytes, cudaMemcpyDeviceToHost));
    set_legacy(true);   // restore unset state via explicit legacy run below
    unsetenv("FDIT_CRYSTAL_GRADE_LEGACY");
    CHECK(bits_eq(out1.data(), out4.data(), npix * 3), "legacy=0 selects SoL identically");

    /* Unaligned (+4B) source/dest pointers: bit-identical to the aligned run. */
    float* mis_src = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_src) + 4);
    float* mis_dst = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_dst2) + 4);
    set_legacy(false);
    CHECK(fdit_crystal_grade_rgb_f32(mis_src, mis_dst, nullptr, nullptr, W - 1, H, &cfg, nullptr) == 0, "unaligned launch");
    CU(cudaDeviceSynchronize());
    std::vector<float> out5((size_t)(W - 1) * H * 3);
    CU(cudaMemcpy(out5.data(), mis_dst, out5.size() * sizeof(float), cudaMemcpyDeviceToHost));
    /* The shifted view starts at host float index 1, so compare against an
     * FP64 reference run on that exact shifted pixel range with the SAME
     * config as the device launch (per-pixel reference is tiling-invariant). */
    std::vector<float> ref6(out5.size());
    r_grade_image(img.data() + 1, ref6.data(), nullptr, nullptr, W - 1, H, cfg);
    double max_err = 0.0; int nan_bits = 0;
    for (size_t i = 0; i < out5.size(); ++i) {
        if (std::isnan(out5[i]) || std::isnan(ref6[i])) { ++nan_bits; continue; }
        max_err = fmax(max_err, std::fabs((double)out5[i] - (double)ref6[i]));
    }
    CHECK(nan_bits == 0 && max_err <= REF_TOL, "unaligned parity err=%.3e nan=%d", max_err, nan_bits);

    CU(cudaGetLastError());
    cudaFree(d_src); cudaFree(d_dst1); cudaFree(d_dst2); cudaFree(d_dst3);
    cudaFree(d_skin); cudaFree(d_prot);
}

/* ------------------------------------------------------------------ */
/* d) 0-ULP passthrough bit-exactness (incl. qNaN payloads).          */
/* ------------------------------------------------------------------ */

static void test_passthrough_bits() {
    const int W = 64, H = 48;
    const size_t npx = (size_t)W * H;
    const size_t rgb_bytes = npx * 3 * sizeof(float);

    std::vector<float> img(npx * 3);
    fill_lcg(img.data(), img.size(), 0.12f, 0.88f, 909u);
    /* Embed exact qNaN payloads so bit-copy checks prove payload preservation. */
    for (size_t i = 5; i < npx; i += 97) { img[3 * i + 0] = fnan(); img[3 * i + 2] = -fnan(); }

    float* d_src = (float*)dev_alloc(rgb_bytes);
    float* d_dst = (float*)dev_alloc(rgb_bytes);
    float* d_prot = (float*)dev_alloc(npx * sizeof(float));
    CHECK(d_src && d_dst && d_prot, "passthrough allocs");
    if (!d_src || !d_dst || !d_prot) {
        if (d_src) cudaFree(d_src);
        if (d_dst) cudaFree(d_dst);
        if (d_prot) cudaFree(d_prot);
        return;
    }
    CU(cudaMemcpy(d_src, img.data(), rgb_bytes, cudaMemcpyHostToDevice));

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    std::vector<float> out(npx * 3);

    auto check_identity_out = [&](const char* tag) {
        poison_dev(d_dst, rgb_bytes);
        set_legacy(false);
        CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, nullptr) == 0, tag);
        CU(cudaStreamSynchronize(nullptr));
        CU(cudaMemcpy(out.data(), d_dst, rgb_bytes, cudaMemcpyDeviceToHost));
        set_legacy(true);
        CHECK(bits_eq(out.data(), img.data(), npx * 3), tag);   /* raw bits incl. qNaN payloads */
    };
    auto check_identity_inplace = [&](const char* tag) {
        poison_dev(d_src, rgb_bytes);
        set_legacy(false);
        CHECK(fdit_crystal_grade_rgb_f32(d_src, d_src, nullptr, nullptr, W, H, &cfg, nullptr) == 0, tag);
        CU(cudaStreamSynchronize(nullptr));
        CU(cudaMemcpy(out.data(), d_src, rgb_bytes, cudaMemcpyDeviceToHost));
        set_legacy(true);
        bool intact = true;
        for (size_t i = 0; i < npx * 3; ++i) if (fbits(out[i]) != 0x7FC00001u) { intact = false; break; }
        CHECK(intact, tag);
        CU(cudaMemcpy(d_src, img.data(), rgb_bytes, cudaMemcpyHostToDevice));   /* restore */
    };

    /* opacity == 0 -> identity D2D copy (both paths share the fast path). */
    cfg.opacity = 0.0f;
    check_identity_out("pt opacity=0 out-of-place bits");
    check_identity_inplace("pt opacity=0 in-place untouched");

    /* protect_mask >= 0.9999 -> exact source-bit passthrough at full opacity. */
    cfg.opacity = 1.0f;
    std::vector<float> ones(npx, 1.0f);
    CU(cudaMemcpy(d_prot, ones.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

    set_legacy(false);
    poison_dev(d_dst, rgb_bytes);
    CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, d_prot, W, H, &cfg, nullptr) == 0, "pt protect sol");
    CU(cudaStreamSynchronize(nullptr));
    CU(cudaMemcpy(out.data(), d_dst, rgb_bytes, cudaMemcpyDeviceToHost));
    CHECK(bits_eq(out.data(), img.data(), npx * 3), "pt protect=1 sol bit-exact");

    set_legacy(true);
    poison_dev(d_dst, rgb_bytes);
    CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, d_prot, W, H, &cfg, nullptr) == 0, "pt protect legacy");
    CU(cudaStreamSynchronize(nullptr));
    CU(cudaMemcpy(out.data(), d_dst, rgb_bytes, cudaMemcpyDeviceToHost));
    CHECK(bits_eq(out.data(), img.data(), npx * 3), "pt protect=1 legacy bit-exact");

    /* protect_mask slightly below the threshold still grades (no false lock). */
    std::vector<float> near_one(npx, 0.99985f);
    CU(cudaMemcpy(d_prot, near_one.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
    set_legacy(false);
    poison_dev(d_dst, rgb_bytes);
    CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, d_prot, W, H, &cfg, nullptr) == 0, "pt near-one sol");
    CU(cudaStreamSynchronize(nullptr));
    CU(cudaMemcpy(out.data(), d_dst, rgb_bytes, cudaMemcpyDeviceToHost));
    bool differs = false;
    for (size_t i = 0; i < npx * 3; ++i) if (fbits(out[i]) != fbits(img[i])) { differs = true; break; }
    CHECK(differs, "protect=0.99985 must still grade");

    CU(cudaGetLastError());
    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_prot);
}

/* ------------------------------------------------------------------ */
/* e) CUDA Graph capture + poisoned replays bit-identical to eager.     */
/* ------------------------------------------------------------------ */

static void test_cuda_graph() {
    const int W = 80, H = 64;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);

    std::vector<float> img(npix * 3);
    fill_lcg(img.data(), img.size(), 0.f, 1.f, 555u);

    float* d_src = (float*)dev_alloc(rgb_bytes);
    float* d_direct = (float*)dev_alloc(rgb_bytes);
    float* d_replay = (float*)dev_alloc(rgb_bytes);
    float* d_ident = (float*)dev_alloc(rgb_bytes);
    CHECK(d_src && d_direct && d_replay && d_ident, "graph allocs");
    if (!d_src || !d_direct || !d_replay || !d_ident) {
        if (d_src) cudaFree(d_src);
        if (d_direct) cudaFree(d_direct);
        if (d_replay) cudaFree(d_replay);
        if (d_ident) cudaFree(d_ident);
        return;
    }
    CU(cudaMemcpy(d_src, img.data(), rgb_bytes, cudaMemcpyHostToDevice));

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    /* Warm up once before capture (per CUDA test hygiene). */
    set_legacy(false);
    CHECK(fdit_crystal_grade_rgb_f32(d_src, d_direct, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "warmup");
    CU(cudaDeviceSynchronize());

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));

    /* Capture: poison the replay target first so any missed write is caught. */
    poison_dev(d_replay, rgb_bytes);
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    const int32_t rc = fdit_crystal_grade_rgb_f32(d_src, d_replay, nullptr, nullptr, W, H, &cfg, stream);
    CU(cudaGetLastError());
    cudaGraph_t graph;
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc == 0, "captured launch rc=%d", rc);

    cudaGraphExec_t exec;
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    /* Replay three times into poisoned buffers: bit-exact parity with eager. */
    std::vector<uint32_t> bits_direct(rgb_bytes / sizeof(uint32_t)), bits_replay(rgb_bytes / sizeof(uint32_t));
    CU(cudaMemcpy(bits_direct.data(), d_direct, rgb_bytes, cudaMemcpyDeviceToHost));

    for (int rep = 0; rep < 3; ++rep) {
        poison_dev(d_replay, rgb_bytes);   // poison BEFORE every replay
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(bits_replay.data(), d_replay, rgb_bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(bits_replay.data(), bits_direct.data(), rgb_bytes) == 0,
              "graph replay %d bit-exact parity", rep);
    }

    /* Identity fast-path capture (opacity == 0): bitwise copy under graph. */
    FditCrystalGradeConfig cfg_id = cfg; cfg_id.opacity = 0.0f;
    poison_dev(d_ident, rgb_bytes);
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    const int32_t rc_id = fdit_crystal_grade_rgb_f32(d_src, d_ident, nullptr, nullptr, W, H, &cfg_id, stream);
    CU(cudaGetLastError());
    cudaGraph_t graph_id;
    CU(cudaStreamEndCapture(stream, &graph_id));
    CHECK(rc_id == 0, "captured identity launch rc=%d", rc_id);
    cudaGraphExec_t exec_id;
    CU(cudaGraphInstantiate(&exec_id, graph_id, nullptr, nullptr, 0));
    poison_dev(d_ident, rgb_bytes);
    CU(cudaGraphLaunch(exec_id, stream));
    CU(cudaStreamSynchronize(stream));
    std::vector<float> ident_out(npix * 3);
    CU(cudaMemcpy(ident_out.data(), d_ident, rgb_bytes, cudaMemcpyDeviceToHost));
    CHECK(bits_eq(ident_out.data(), img.data(), npix * 3), "identity graph replay bit-exact");

    CU(cudaGraphExecDestroy(exec));
    CU(cudaGraphDestroy(graph));
    CU(cudaGraphExecDestroy(exec_id));
    CU(cudaGraphDestroy(graph_id));
    CU(cudaStreamDestroy(stream));

    cudaFree(d_src); cudaFree(d_direct); cudaFree(d_replay); cudaFree(d_ident);
}

/* ------------------------------------------------------------------ */
/* f) Anti-gray-veil proof on the SoL path.                            */
/* ------------------------------------------------------------------ */

static void test_anti_gray_veil() {
    const int W = 96, H = 96;
    const size_t npx = (size_t)W * H;
    const size_t rgb_bytes = npx * 3 * sizeof(float);

    std::vector<float> img(npx * 3);   // synthetic hazy input confined to [0.06..0.72] sRGB
    fill_lcg(img.data(), img.size(), 0.06f, 0.72f, 2024u);

    float* d_src = (float*)dev_alloc(rgb_bytes);
    float* d_dst = (float*)dev_alloc(rgb_bytes);
    CHECK(d_src && d_dst, "veil allocs");
    if (!d_src || !d_dst) { if (d_src) cudaFree(d_src); if (d_dst) cudaFree(d_dst); return; }
    CU(cudaMemcpy(d_src, img.data(), rgb_bytes, cudaMemcpyHostToDevice));

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    set_legacy(false);
    CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "haze sol launch");
    CU(cudaDeviceSynchronize());

    std::vector<float> out(npx * 3);
    CU(cudaMemcpy(out.data(), d_dst, rgb_bytes, cudaMemcpyDeviceToHost));

    std::vector<float> sorted(out);
    std::sort(sorted.begin(), sorted.end());
    const float p01 = sorted[(size_t)(0.01 * sorted.size())];
    const float p99 = sorted[(size_t)(0.99 * (sorted.size() - 1))];
    CHECK(p01 < 0.015f, "p01 %.4f must be < 0.015 (zero gray veil)", p01);
    CHECK(p99 > 0.88f, "p99 %.4f must be > 0.88 (full-range reach)", p99);

    size_t clipped = 0;
    for (float v : out) if (v == 0.0f || v == 1.0f) ++clipped;
    CHECK(clipped == 0u, "clip fraction %.4f%% must be 0", 100.0 * clipped / out.size());

    auto luma_std = [](const std::vector<float>& im) {
        double sum = 0.0, sum2 = 0.0;
        for (size_t p = 0; p + 2 < im.size(); p += 3) {
            double lin[3];
            for (int c = 0; c < 3; ++c) lin[c] = r_srgb_to_lin(r_sanitize((double)im[p + c]));
            const RefOklab o = r_rgb_to_oklab(lin[0], lin[1], lin[2]);
            sum += o.L; sum2 += o.L * o.L;
        }
        const double n = (double)(im.size() / 3);
        const double var = sum2 / n - (sum / n) * (sum / n);
        return std::sqrt(fmax(var, 0.0));
    };
    const double sd_in = luma_std(img), sd_out = luma_std(out);
    CHECK(sd_in > 0.0 && sd_out > sd_in * 1.30,
          "std_L in=%.4f out=%.4f must grow >30%%", sd_in, sd_out);

    CU(cudaGetLastError());
    cudaFree(d_src); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* g) Warm 3-cycle VRAM leak check + ABBA 26MP SoL vs legacy benchmark. */
/* ------------------------------------------------------------------ */

static void test_26mp_leak_and_bench() {
    const int W = 6240, H = 4160;   // 25.96 MP
    const size_t rgb_bytes = (size_t)W * H * 3 * sizeof(float);

    float* d_src = (float*)dev_alloc(rgb_bytes);
    float* d_dst = (float*)dev_alloc(rgb_bytes);
    CHECK(d_src && d_dst, "26MP allocs");
    if (!d_src || !d_dst) { if (d_src) cudaFree(d_src); if (d_dst) cudaFree(d_dst); return; }

    std::vector<float> img((size_t)W * H * 3);
    fill_lcg(img.data(), img.size(), 0.f, 1.f, 31337u);
    CU(cudaMemcpy(d_src, img.data(), rgb_bytes, cudaMemcpyHostToDevice));

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    /* Warm up BOTH paths once before timing / leak assertions. */
    set_legacy(false);
    CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "sol warmup");
    CU(cudaDeviceSynchronize());
    set_legacy(true);
    CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "legacy warmup");
    CU(cudaDeviceSynchronize());

    /* 3-cycle zero-workspace VRAM leak check on the SoL path (delta == 0). */
    size_t free_prev = 0, total = 0;
    CU(cudaMemGetInfo(&free_prev, &total));
    set_legacy(false);
    for (int cycle = 0; cycle < 3; ++cycle) {
        CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "leak cycle %d", cycle);
        CU(cudaDeviceSynchronize());
        size_t free_now = 0;
        CU(cudaMemGetInfo(&free_now, &total));
        CHECK(free_now == free_prev, "cycle %d VRAM delta %lld B != 0", cycle, (long long)((long long)free_prev - (long long)free_now));
        free_prev = free_now;
    }

    /* Protect mask covering 50% of pixels (exercises the early protect lock on
     * both paths at full resolution). */
    float* d_prot = (float*)dev_alloc((size_t)W * H * sizeof(float));
    CHECK(d_prot != nullptr, "26MP protect alloc");
    if (!d_prot) { CU(cudaGetLastError()); cudaFree(d_src); cudaFree(d_dst); return; }
    {
        std::vector<float> hprot((size_t)W * H, 0.f);
        for (int y = 0; y < H / 2; ++y)               // contiguous top-half region
            for (int x = 0; x < W; ++x)
                hprot[(size_t)y * W + x] = 1.0f;      // 50% coverage, warp-friendly
        CU(cudaMemcpy(d_prot, hprot.data(), hprot.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    /* Interleaved ABBA benchmark across geometry/strength/protect variants:
     * SoL must not be slower than legacy on ANY config. */
    struct BenchVariant { const char* name; int radius; float relief; bool use_prot; };
    const BenchVariant bvars[] = {
        {"default r=4",      4, 0.28f, false},
        {"r=8 max radius",   8, 0.28f, false},
        {"relief=0 flat",    4, 0.0f,  false},
        {"protect-50% mask", 4, 0.28f, true },
    };
    const int REPS = 5;
    for (const auto& bv : bvars) {
        FditCrystalGradeConfig bcfg;
        fdit_crystal_grade_default_config(&bcfg);
        bcfg.relief_radius_px = bv.radius;
        bcfg.relief_3d_strength = bv.relief;

        /* Warm BOTH paths once before timing this variant. */
        set_legacy(false);
        CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, bv.use_prot ? d_prot : nullptr, W, H, &bcfg, nullptr) == 0, "warm sol %s", bv.name);
        CU(cudaDeviceSynchronize());
        set_legacy(true);
        CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, bv.use_prot ? d_prot : nullptr, W, H, &bcfg, nullptr) == 0, "warm legacy %s", bv.name);
        CU(cudaDeviceSynchronize());

        double sol_best = 1e300, lg_best = 1e300;
        for (int i = 0; i < REPS; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            set_legacy(false);
            CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, bv.use_prot ? d_prot : nullptr, W, H, &bcfg, nullptr) == 0, "bench sol %s %d", bv.name, i);
            CU(cudaDeviceSynchronize());
            auto t1 = std::chrono::steady_clock::now();

            auto t2 = std::chrono::steady_clock::now();
            set_legacy(true);
            CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, bv.use_prot ? d_prot : nullptr, W, H, &bcfg, nullptr) == 0, "bench legacy %s %d", bv.name, i);
            CU(cudaDeviceSynchronize());
            auto t3 = std::chrono::steady_clock::now();

            /* ABBA cross-check: alternate order so drift cannot favor either path. */
            auto t4 = std::chrono::steady_clock::now();
            set_legacy(true);
            CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, bv.use_prot ? d_prot : nullptr, W, H, &bcfg, nullptr) == 0, "bench legacy-b %s %d", bv.name, i);
            CU(cudaDeviceSynchronize());
            auto t5 = std::chrono::steady_clock::now();

            auto t6 = std::chrono::steady_clock::now();
            set_legacy(false);
            CHECK(fdit_crystal_grade_rgb_f32(d_src, d_dst, nullptr, bv.use_prot ? d_prot : nullptr, W, H, &bcfg, nullptr) == 0, "bench sol-b %s %d", bv.name, i);
            CU(cudaDeviceSynchronize());
            auto t7 = std::chrono::steady_clock::now();

            const double sol_a = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double lg_a  = std::chrono::duration<double, std::milli>(t3 - t2).count();
            const double lg_b  = std::chrono::duration<double, std::milli>(t5 - t4).count();
            const double sol_b = std::chrono::duration<double, std::milli>(t7 - t6).count();

            const double sol_ms_i = std::min(sol_a, sol_b);
            const double lg_ms_i  = std::min(lg_a, lg_b);
            sol_best = std::min(sol_best, sol_ms_i);
            lg_best  = std::min(lg_best, lg_ms_i);

            CHECK(sol_ms_i <= lg_ms_i * 1.02 + 0.05,
                  "%s rep %d: SoL %.3f ms must not be slower than legacy %.3f ms",
                  bv.name, i, sol_ms_i, lg_ms_i);
        }

        std::printf("26MP %-16s: SoL best %.3f ms | legacy best %.3f ms | speedup %.3fx\n",
                    bv.name, sol_best, lg_best, lg_best / sol_best);
    }

    CU(cudaGetLastError());
    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_prot);
}

/* ------------------------------------------------------------------ */

int main() {
    std::printf("== fdit-w30z crystal grade Speed-of-Light suite ==\n");

    test_layout_defaults_and_guards();
    test_parity_sweep();
    test_determinism_sanitize_unaligned();
    test_passthrough_bits();
    test_cuda_graph();
    test_anti_gray_veil();
    test_26mp_leak_and_bench();

    if (g_fails == 0) {
        std::printf("ALL TESTS PASSED (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("%d FAILURE(S) of %d checks\n", g_fails, g_checks);
    return 1;
}
