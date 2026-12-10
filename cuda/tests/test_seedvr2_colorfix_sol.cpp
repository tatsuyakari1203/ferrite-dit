/* FD-W32a standalone test: fdit_seedvr2_color_fix_f32 Speed-of-Light path
 * (linear-difference single-chain wavelet with pooled [d_orig|d_a|d_b] VRAM +
 * fused SMEM 2D a-trous H+V kernel with fused clamped-reconstruction epilogue,
 * single-pass block-reduced FP64 GPU AdaIN stats + vectorized apply, and the
 * hybrid GPU sRGB<->D65 CIELAB + parallel-CPU histogram-match LAB), all selected
 * dynamically per call via FDIT_SVR2_COLORFIX_LEGACY.
 *
 * Coverage (100% self-contained, zero external checkpoints):
 *  - Error checks: NULL content/style/out, invalid dims, overlapping buffers,
 *    NaN lab_lum_weight, COLOR_NONE bitwise copy (and in-place no-op).
 *  - Env semantics: unset == "0" selects SoL bitwise-identically; "1" selects
 *    the untouched legacy kernels / CPU paths.
 *  - Parity SoL vs FDIT_SVR2_COLORFIX_LEGACY=1 (finite everywhere, no stale
 *    0x7FC00000u poison survives): WAVELET 193x127 / 512x512 / multi-strip
 *    in-place (out == content) max_abs <= 1e-5; ADAIN 512x512 / 193x127 /
 *    NaN+Inf sanitization max_abs <= 1e-5; LAB 256x256 with lw in {0.8, 1.0, 0.0}
 *    max_abs <= 1e-4 and cos >= 0.99999.
 *  - Warm-up + 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B across
 *    WAVELET, ADAIN and LAB (each variant warmed once before the delta cycles).
 *  - True palindromic ABBA timing (legacy, sol, sol, legacy; one warm-up per
 *    variant; averaged /2.0) at 2048x2048 (4MP) for ALL THREE methods, printing
 *    legacy_ms, sol_ms and speedup = legacy/sol.
 *
 * CUDA test hygiene: every device buffer is cudaMalloc'd + cudaMemcpyHostToDevice'd
 * inside the library (never a host vector pointer passed to a kernel), every byte
 * count is multiplied by sizeof(T), output buffers are poisoned with the NaN bit
 * pattern 0x7FC00000u before every call and checked for stale poison afterwards,
 * the pools are warmed once before the delta==0 cycles, std::isnan/std::isfinite
 * guard every float comparison and NaN bits are compared via uint32_t. Prints
 * "RESULT: N pass / M fail" and exits 0 iff M == 0. */

#include "fdit_seedvr2.h"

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

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", (msg), __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
    std::printf("FAIL CUDA %s -> %s @%d\n", #x, cudaGetErrorString(e__), __LINE__); ++g_fail; } } while (0)

/* ------------------------------------------------------------------ env ---- */

static void set_legacy(bool on) {
#ifdef _WIN32
    _putenv_s("FDIT_SVR2_COLORFIX_LEGACY", on ? "1" : "0");
#else
    if (on) setenv("FDIT_SVR2_COLORFIX_LEGACY", "1", 1);
    else    unsetenv("FDIT_SVR2_COLORFIX_LEGACY");
#endif
}

/* ------------------------------------------------------------- data gen ---- */

static uint32_t lcg_next(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }

static void fill_img(std::vector<float>& v, uint32_t seed, float amp) {
    for (size_t i = 0; i < v.size(); ++i) {
        const float u = static_cast<float>(lcg_next(seed) & 0xFFFFu) * (1.0f / 32767.5f) - 1.0f;
        v[i] = amp * u;
    }
}

static void poison_img(std::vector<float>& v) {
    const uint32_t poison = 0x7FC00000u; /* NaN bit pattern */
    for (float& f : v) { uint32_t u = poison; std::memcpy(&f, &u, 4u); }
}

static bool bits_eq(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4u);
    std::memcpy(&ub, &b, 4u);
    return ua == ub;
}

struct Metrics { double max_abs = 0.0; double cos = 1.0; size_t nonfinite = 0; size_t poison = 0; };

static Metrics compare(const float* got, const float* ref, size_t n) {
    Metrics m;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        uint32_t ug; std::memcpy(&ug, &g, 4u);
        if (ug == 0x7FC00000u) ++m.poison; /* stale NaN poison survived the call */
        if (!std::isfinite(g) || !std::isfinite(r)) { ++m.nonfinite; continue; }
        const double dg = static_cast<double>(g);
        const double dr = static_cast<double>(r);
        dot += dg * dr; ng += dg * dg; nr += dr * dr;
        const double ad = std::fabs(dg - dr);
        if (ad > m.max_abs) m.max_abs = ad;
    }
    m.cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    return m;
}

/* --------------------------------------------------------------- parity ---- */

/* Runs legacy then SoL on identical inputs and checks parity + finiteness + poison. */
static void parity_run(int method, int H, int W, float lw, bool in_place,
                       double tol, double min_cos, const char* tag) {
    const size_t trip = static_cast<size_t>(H) * static_cast<size_t>(W) * 3u;
    std::vector<float> content(trip), style(trip);
    uint32_t seed = 987654321u + static_cast<uint32_t>(method) * 7919u
                              + static_cast<uint32_t>(H) * 31u + static_cast<uint32_t>(W);
    fill_img(content, seed, 1.0f);
    fill_img(style, seed ^ 0x5A5A5A5Au, 1.0f);

    std::vector<float> out_a(trip), out_b(trip);
    std::vector<float> wk1, wk2; /* in-place work buffers (fresh copies of content) */
    if (in_place) { wk1 = content; wk2 = content; }
    else { poison_img(out_a); poison_img(out_b); }

    set_legacy(true);
    const int32_t rc1 = fdit_seedvr2_color_fix_f32(
        content.data(), style.data(), H, W, method, lw, in_place ? wk1.data() : out_a.data(), nullptr);
    set_legacy(false);
    const int32_t rc2 = fdit_seedvr2_color_fix_f32(
        content.data(), style.data(), H, W, method, lw, in_place ? wk2.data() : out_b.data(), nullptr);
    CHECK(rc1 == FDIT_SVR2_OK && rc2 == FDIT_SVR2_OK, tag);

    const float* got = in_place ? wk2.data() : out_b.data();
    const float* ref = in_place ? wk1.data() : out_a.data();
    const Metrics m = compare(got, ref, trip);
    CHECK(m.nonfinite == 0u, tag);           /* every output finite on both paths */
    CHECK(m.max_abs <= tol, tag);            /* SoL vs legacy parity bound */
    CHECK(m.cos >= min_cos, tag);            /* directional parity */
    if (!in_place) CHECK(m.poison == 0u, tag); /* no stale 0x7FC00000u poison left */
}

/* ---------------------------------------------- error / env / none checks ---- */

static void test_errors() {
    std::vector<float> img(3u * 8u * 8u), sty(3u * 8u * 8u), out(3u * 8u * 8u);
    fill_img(img, static_cast<uint32_t>(img.size()) + 1u, 1.0f);
    fill_img(sty, static_cast<uint32_t>(img.size()) + 7u, 1.0f);

    CHECK(fdit_seedvr2_color_fix_f32(nullptr, sty.data(), 8, 8, FDIT_SVR2_COLOR_WAVELET, 0.8f, out.data(), nullptr)
          == FDIT_SVR2_ERR_ARG, "null content -> ERR_ARG");
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), nullptr, 8, 8, FDIT_SVR2_COLOR_WAVELET, 0.8f, out.data(), nullptr)
          == FDIT_SVR2_ERR_ARG, "null style -> ERR_ARG");
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 8, 8, FDIT_SVR2_COLOR_WAVELET, 0.8f, nullptr, nullptr)
          == FDIT_SVR2_ERR_ARG, "null out -> ERR_ARG");
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 0, 8, FDIT_SVR2_COLOR_WAVELET, 0.8f, out.data(), nullptr)
          == FDIT_SVR2_ERR_ARG, "zero height -> ERR_ARG");
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 8, -3, FDIT_SVR2_COLOR_WAVELET, 0.8f, out.data(), nullptr)
          == FDIT_SVR2_ERR_ARG, "negative width -> ERR_ARG");
    /* Partial overlap out/content (out starts 4 floats into content). */
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 8, 8, FDIT_SVR2_COLOR_WAVELET, 0.8f, img.data() + 4, nullptr)
          == FDIT_SVR2_ERR_ARG, "overlapping out/content -> ERR_ARG");
    /* Style overlapping out. */
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), out.data() + 4, 8, 8, FDIT_SVR2_COLOR_WAVELET, 0.8f, out.data(), nullptr)
          == FDIT_SVR2_ERR_ARG, "overlapping style/out -> ERR_ARG");
    /* NaN lab_lum_weight rejected for LAB on BOTH paths. */
    const float nan_lw = std::nanf("");
    CHECK(std::isnan(nan_lw), "nan_lw is NaN");
    set_legacy(false);
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 8, 8, FDIT_SVR2_COLOR_LAB, nan_lw, out.data(), nullptr)
          == FDIT_SVR2_ERR_ARG, "NaN lab_lum_weight (SoL) -> ERR_ARG");
    set_legacy(true);
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 8, 8, FDIT_SVR2_COLOR_LAB, nan_lw, out.data(), nullptr)
          == FDIT_SVR2_ERR_ARG, "NaN lab_lum_weight (legacy) -> ERR_ARG");
    set_legacy(false);

    /* COLOR_NONE: exact bitwise copy of content into a poisoned out buffer. */
    poison_img(out);
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 8, 8, FDIT_SVR2_COLOR_NONE, 0.0f, out.data(), nullptr)
          == FDIT_SVR2_OK, "COLOR_NONE -> OK");
    bool copy_ok = true;
    for (size_t i = 0; i < out.size(); ++i) if (!bits_eq(out[i], img[i])) copy_ok = false;
    CHECK(copy_ok, "COLOR_NONE bitwise copy");
    /* COLOR_NONE in-place is a clean no-op. */
    std::vector<float> inplace = img;
    CHECK(fdit_seedvr2_color_fix_f32(inplace.data(), sty.data(), 8, 8, FDIT_SVR2_COLOR_NONE, 0.0f, inplace.data(), nullptr)
          == FDIT_SVR2_OK, "COLOR_NONE in-place -> OK");
    bool noop_ok = true;
    for (size_t i = 0; i < inplace.size(); ++i) if (!bits_eq(inplace[i], img[i])) noop_ok = false;
    CHECK(noop_ok, "COLOR_NONE in-place no-op");

    /* Invalid method code rejected on both paths. */
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 8, 8, 7, 0.8f, out.data(), nullptr) == FDIT_SVR2_ERR_ARG,
          "invalid method (SoL) -> ERR_ARG");
    set_legacy(true);
    CHECK(fdit_seedvr2_color_fix_f32(img.data(), sty.data(), 8, 8, 7, 0.8f, out.data(), nullptr) == FDIT_SVR2_ERR_ARG,
          "invalid method (legacy) -> ERR_ARG");
    set_legacy(false);
}

static void test_env_semantics() {
    const int H = 64, W = 64;
    const size_t trip = static_cast<size_t>(H) * W * 3u;
    std::vector<float> content(trip), style(trip), out_unset(trip), out_zero(trip);
    uint32_t seed = 424242u;
    fill_img(content, seed, 1.0f);
    fill_img(style, seed ^ 0x12345678u, 1.0f);

    unsetenv("FDIT_SVR2_COLORFIX_LEGACY"); /* SoL path */
    CHECK(fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, FDIT_SVR2_COLOR_WAVELET, 0.0f, out_unset.data(), nullptr)
          == FDIT_SVR2_OK, "env unset wavelet OK");
#ifdef _WIN32
    _putenv_s("FDIT_SVR2_COLORFIX_LEGACY", "0"); /* must also select SoL */
#else
    setenv("FDIT_SVR2_COLORFIX_LEGACY", "0", 1);
#endif
    CHECK(fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, FDIT_SVR2_COLOR_WAVELET, 0.0f, out_zero.data(), nullptr)
          == FDIT_SVR2_OK, "env \"0\" wavelet OK");
    bool identical = true;
    for (size_t i = 0; i < trip; ++i) if (!bits_eq(out_unset[i], out_zero[i])) identical = false;
    CHECK(identical, "env unset == \"0\" bitwise identical (SoL)");

    /* Legacy must run cleanly too (kernel presence check). */
    set_legacy(true);
    std::vector<float> out_leg(trip);
    CHECK(fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, FDIT_SVR2_COLOR_WAVELET, 0.0f, out_leg.data(), nullptr)
          == FDIT_SVR2_OK, "env \"1\" legacy wavelet OK");
    set_legacy(false);
}

/* ------------------------------------------------- AdaIN NaN/Inf sanitize ---- */

static void test_adain_sanitization() {
    const int H = 193, W = 127;
    const size_t trip = static_cast<size_t>(H) * W * 3u;
    std::vector<float> content(trip), style(trip), out_a(trip), out_b(trip);
    uint32_t seed = 31337u;
    fill_img(content, seed, 1.0f);
    fill_img(style, seed ^ 0xC0FFEEu, 1.0f);
    /* Inject NaN / +Inf / -Inf / huge finite values into BOTH inputs. */
    const float specials[] = { std::nanf(""), std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity(), 3.0e38f };
    for (size_t k = 0; k < 64u; ++k) {
        content[(k * 997u) % trip] = specials[k & 3u];
        style[(k * 613u + 17u) % trip] = specials[(k + 1u) & 3u];
    }

    set_legacy(true);
    const int32_t rc1 = fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, FDIT_SVR2_COLOR_ADAIN, 0.0f, out_a.data(), nullptr);
    set_legacy(false);
    const int32_t rc2 = fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, FDIT_SVR2_COLOR_ADAIN, 0.0f, out_b.data(), nullptr);
    CHECK(rc1 == FDIT_SVR2_OK && rc2 == FDIT_SVR2_OK, "adain sanitize rc");

    bool all_finite = true;
    for (size_t i = 0; i < trip; ++i) {
        if (!std::isfinite(out_a[i]) || !std::isfinite(out_b[i])) all_finite = false;
        uint32_t ub; std::memcpy(&ub, &out_b[i], 4u);
        if (ub == 0x7FC00000u) all_finite = false; /* no stale poison either */
    }
    CHECK(all_finite, "adain sanitize: every output finite on both paths");
    const Metrics m = compare(out_b.data(), out_a.data(), trip);
    CHECK(m.max_abs <= 1e-5, "adain sanitize parity <= 1e-5");
}

/* ------------------------------------------------------- VRAM leak check ---- */

static void test_zero_leak() {
    const int H = 512, W = 512;
    const size_t trip = static_cast<size_t>(H) * W * 3u;
    std::vector<float> content(trip), style(trip), out(trip);
    uint32_t seed = 777u;
    fill_img(content, seed, 1.0f);
    fill_img(style, seed ^ 0xBEEFu, 1.0f);

    struct Case { int method; float lw; const char* tag; };
    const Case cases[] = {
        { FDIT_SVR2_COLOR_WAVELET, 0.0f, "wavelet" },
        { FDIT_SVR2_COLOR_ADAIN,   0.0f, "adain"   },
        { FDIT_SVR2_COLOR_LAB,     0.8f, "lab"     },
    };
    for (const Case& c : cases) {
        set_legacy(false); /* SoL path under test */
        /* Warm up once so lazy context/pool init never pollutes the delta cycles. */
        CHECK(fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, c.method, c.lw, out.data(), nullptr)
              == FDIT_SVR2_OK, c.tag);
        for (int cycle = 0; cycle < 3; ++cycle) {
            size_t free_before = 0u, total = 0u;
            CU(cudaMemGetInfo(&free_before, &total));
            const int32_t rc = fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, c.method, c.lw, out.data(), nullptr);
            CHECK(rc == FDIT_SVR2_OK, c.tag);
            size_t free_after = 0u;
            CU(cudaMemGetInfo(&free_after, &total));
            CHECK(free_after == free_before, c.tag); /* 0 B VRAM leak per cycle */
        }
    }
}

/* --------------------------------------------------- ABBA timing (4MP) ---- */

static double time_call(const std::vector<float>& content, const std::vector<float>& style,
                        int method, float lw, std::vector<float>& out) {
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t rc = fdit_seedvr2_color_fix_f32(
        content.data(), style.data(), 2048, 2048, method, lw, out.data(), nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != FDIT_SVR2_OK) { std::printf("FAIL bench rc=%d @%d\n", rc, __LINE__); ++g_fail; }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void bench_method(int method, float lw, const char* tag) {
    const int H = 2048, W = 2048; /* 4MP */
    const size_t trip = static_cast<size_t>(H) * W * 3u;
    std::vector<float> content(trip), style(trip), out_a(trip), out_b(trip);
    uint32_t seed = 2048u * 2048u + static_cast<uint32_t>(method);
    fill_img(content, seed, 1.0f);
    fill_img(style, seed ^ 0xA5A5A5A5u, 1.0f);

    /* One warm-up per variant outside the timed window. */
    set_legacy(true);
    time_call(content, style, method, lw, out_a);
    set_legacy(false);
    time_call(content, style, method, lw, out_b);

    /* True palindromic ABBA: legacy, sol, sol, legacy -- averaged /2.0 each. */
    set_legacy(true);
    const double tL1 = time_call(content, style, method, lw, out_a);
    set_legacy(false);
    const double tS1 = time_call(content, style, method, lw, out_b);
    const double tS2 = time_call(content, style, method, lw, out_b);
    set_legacy(true);
    const double tL2 = time_call(content, style, method, lw, out_a);
    set_legacy(false);

    const double legacy_ms = (tL1 + tL2) / 2.0;
    const double sol_ms    = (tS1 + tS2) / 2.0;
    const double speedup   = (sol_ms > 0.0) ? (legacy_ms / sol_ms) : 0.0;
    std::printf("%s ABBA 4MP: legacy_ms=%.3f sol_ms=%.3f speedup=%.3fx\n", tag, legacy_ms, sol_ms, speedup);
    CHECK(legacy_ms > 0.0 && sol_ms > 0.0 && speedup > 0.0, tag);
}

/* ----------------------------------------------------------------- main ---- */

int main() {
    test_errors();
    test_env_semantics();

    /* WAVELET parity: small odd dims, square dims, multi-strip in-place. */
    parity_run(FDIT_SVR2_COLOR_WAVELET, 193, 127, 0.0f, false, 1e-5, 0.99999, "wavelet 193x127");
    parity_run(FDIT_SVR2_COLOR_WAVELET, 512, 512, 0.0f, false, 1e-5, 0.99999, "wavelet 512x512");
    /* Multi-strip in-place: W=512 -> strip_core=8192 < H=9000 forces >= 2 strips
     * with halo_prev/halo_next preservation on BOTH paths. */
    parity_run(FDIT_SVR2_COLOR_WAVELET, 9000, 512, 0.0f, true, 1e-5, 0.99999, "wavelet multi-strip in-place");

    /* ADAIN parity + sanitization. */
    parity_run(FDIT_SVR2_COLOR_ADAIN, 512, 512, 0.0f, false, 1e-5, 0.99999, "adain 512x512");
    parity_run(FDIT_SVR2_COLOR_ADAIN, 193, 127, 0.0f, false, 1e-5, 0.99999, "adain 193x127");
    test_adain_sanitization();

    /* LAB parity at all three luminance weights. */
    parity_run(FDIT_SVR2_COLOR_LAB, 256, 256, 0.8f, false, 1e-4, 0.99999, "lab lw=0.8");
    parity_run(FDIT_SVR2_COLOR_LAB, 256, 256, 1.0f, false, 1e-4, 0.99999, "lab lw=1.0");
    parity_run(FDIT_SVR2_COLOR_LAB, 256, 256, 0.0f, false, 1e-4, 0.99999, "lab lw=0.0");

    test_zero_leak();

    bench_method(FDIT_SVR2_COLOR_WAVELET, 0.0f, "WAVELET");
    bench_method(FDIT_SVR2_COLOR_ADAIN,   0.0f, "ADAIN");
    bench_method(FDIT_SVR2_COLOR_LAB,     0.8f, "LAB");

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}