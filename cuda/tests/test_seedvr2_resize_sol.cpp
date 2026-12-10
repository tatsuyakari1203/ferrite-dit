/* Ferrite-DiT Wave FD-W32c -- test_seedvr2_resize_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the host-side
 * clamped Mitchell-Netravali separable resize (RGB8 HWC -> NCHW FP32 [0,1])
 * via the single public FDIT_API export fdit_seedvr2_resize_mitchell_rgb8_to_f32
 * from fdit_optical_v4.h. ZERO private paths/names.
 *
 * Coverage:
 *   - Contract/error matrix: null src / null dst, invalid dims (0 / negative /
 *     > 32768), non-4B-aligned dst pointer, single-pass downscale ratio > 64x
 *     on BOTH axes, non-finite ar_strength (NaN / +Inf / -Inf) and finite
 *     out-of-range ar_strength (-0.5 / 1.5) -> FDIT_OPT_ERR_ARG everywhere.
 *   - 0-ULP bit-exact parity (exact uint32_t bit equality via memcpy AND
 *     max_abs == 0.0) of the default SoL multi-threaded path vs the VERBATIM
 *     legacy single-threaded path selected by FDIT_SVR2_RESIZE_LEGACY=1
 *     (read on every call) across:
 *       a) Identity 193x127 and 1024x1024
 *       b) Upscale 256x192 -> 640x480 (linear_light=1 ar=0.85, linear_light=1
 *          ar=0.0, linear_light=0 ar=1.0)
 *       c) Downscale 640x480 -> 257x193 (odd dims! linear_light=1 ar=0.85,
 *          linear_light=0 ar=0.5)
 *       d) Extreme small 2x2 -> 5x7 and 7x5 -> 2x2
 *   - Determinism: two consecutive SoL runs bit-identical (whole-buffer
 *     uint32 memcmp), and FDIT_SVR2_RESIZE_LEGACY="0" explicitly selects the
 *     SoL path with bits identical to the env-unset run.
 *   - True palindromic ABBA timing (legacy, sol, sol, legacy; one warm-up per
 *     variant; averaged /2.0) printing legacy_ms, sol_ms and speedup on:
 *       * 1920x1080 -> 3840x2160 upscale (linear_light=1, ar=0.85)
 *       * 3840x2160 -> 1920x1080 downscale (linear_light=1, ar=0.85)
 *       * 3840x2160 -> 3840x2160 identity
 *
 * CUDA test hygiene honored throughout: fdit_seedvr2_resize_mitchell_rgb8_to_f32
 * is a pure HOST path (zero device calls), so host std::vector::data() buffers
 * are passed directly and legitimately; every cudaMemcpy-style byte count in
 * this file is an explicit sizeof(T) product; output buffers are poisoned with
 * a sentinel before every run; NaN checks use std::isnan (never `x != NAN`)
 * with NaN bits compared via uint32_t; there are no CUDA Graph captures or
 * cudaMemGetInfo leak cycles to poison/warm because no device memory exists.
 */

#include "fdit_optical_v4.h"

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

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

/* FD-W32c dynamic per-call opt-out mirror: "1" selects the untouched legacy
 * single-threaded path; unset / anything else selects the SoL path. */
static void set_legacy_env(bool on) {
    if (on) {
        setenv("FDIT_SVR2_RESIZE_LEGACY", "1", 1);
    } else {
        unsetenv("FDIT_SVR2_RESIZE_LEGACY");
    }
}

struct TestImg {
    int w = 0, h = 0;
    std::vector<uint8_t> px; /* HWC RGB8 */
};

static TestImg make_img(int w, int h, uint64_t seed) {
    TestImg im;
    im.w = w; im.h = h;
    im.px.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0u);
    uint64_t s = seed | 1ull; /* xorshift64* deterministic fill */
    for (uint8_t& b : im.px) {
        s ^= s << 13u; s ^= s >> 7u; s ^= s << 17u;
        b = static_cast<uint8_t>(s >> 24u);
    }
    return im;
}

/* Poison the whole dst buffer with a sentinel, run the resize, return rc. */
static int32_t run_resize(const TestImg& src, int dw, int dh, float ar, int ll,
                          std::vector<float>& dst) {
    dst.assign(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3u,
               std::numeric_limits<float>::quiet_NaN()); /* poison before every run */
    return fdit_seedvr2_resize_mitchell_rgb8_to_f32(
        src.px.data(), src.w, src.h, dst.data(), dw, dh, ar, ll);
}

/* Exact uint32 bit equality via memcpy + max_abs accumulation. */
static bool bit_parity(const std::vector<float>& a, const std::vector<float>& b,
                       double& max_abs) {
    max_abs = 0.0;
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) return false; /* NaN bits compared exactly via uint32_t */
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > max_abs) max_abs = d;
    }
    return true;
}

static void parity_case(const TestImg& src, int dw, int dh, float ar, int ll,
                        const char* tag) {
    std::vector<float> a, b;
    set_legacy_env(true);
    const int32_t rc_a = run_resize(src, dw, dh, ar, ll, a);
    set_legacy_env(false);
    const int32_t rc_b = run_resize(src, dw, dh, ar, ll, b);
    CHECK(rc_a == FDIT_OPT_OK && rc_b == FDIT_OPT_OK, tag);
    double max_abs = 1.0;
    CHECK(bit_parity(a, b, max_abs), tag);          /* exact uint32 bit equality */
    CHECK(max_abs == 0.0, tag);                     /* max_abs must be exactly 0 */
    size_t nan_count = 0;
    for (float v : a) { if (std::isnan(v)) ++nan_count; } /* never `v != NAN` */
    CHECK(nan_count == 0u, tag);
}

static void contract_tests() {
    const TestImg s8 = make_img(8, 8, 12345ull);
    std::vector<float> d(8 * 8 * 3u, 0.0f);

    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              nullptr, 8, 8, d.data(), 8, 8, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "null src -> ERR_ARG");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, 8, nullptr, 8, 8, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "null dst -> ERR_ARG");

    /* Non-4B-aligned dst pointer (+1 byte). */
    alignas(float) float buf[8 * 8 * 3];
    float* mis = reinterpret_cast<float*>(reinterpret_cast<char*>(buf) + 1);
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, 8, mis, 8, 8, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "non-4B-aligned dst -> ERR_ARG");

    /* Invalid dims: zero / negative / above kMaxImgDim (32768). */
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 0, 8, d.data(), 8, 8, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "src_w == 0 -> ERR_ARG");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, -3, d.data(), 8, 8, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "src_h < 0 -> ERR_ARG");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, 8, d.data(), 8, 0, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "dst_h == 0 -> ERR_ARG");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 32769, 1, d.data(), 1, 1, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "src_w > 32768 -> ERR_ARG");

    /* Single-pass downscale ratio > 64x on BOTH axes. */
    const TestImg s65 = make_img(65, 2, 999ull);
    const TestImg s265 = make_img(2, 65, 998ull);
    std::vector<float> d1(3u, 0.0f);
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s65.px.data(), 65, 2, d1.data(), 1, 2, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "src_w > 64 * dst_w -> ERR_ARG");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s265.px.data(), 2, 65, d1.data(), 2, 1, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "src_h > 64 * dst_h -> ERR_ARG");

    /* Non-finite ar_strength (NaN bits verified via std::isnan guard below). */
    const float nan_ar = std::numeric_limits<float>::quiet_NaN();
    const float inf_ar = std::numeric_limits<float>::infinity();
    CHECK(std::isnan(nan_ar), "NaN fixture is NaN");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, 8, d.data(), 4, 4, nan_ar, 1) == FDIT_OPT_ERR_ARG,
          "ar_strength NaN -> ERR_ARG");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, 8, d.data(), 4, 4, inf_ar, 1) == FDIT_OPT_ERR_ARG,
          "ar_strength +Inf -> ERR_ARG");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, 8, d.data(), 4, 4, -inf_ar, 1) == FDIT_OPT_ERR_ARG,
          "ar_strength -Inf -> ERR_ARG");
    /* Finite out-of-range ar_strength also rejected by the contract. */
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, 8, d.data(), 4, 4, -0.5f, 1) == FDIT_OPT_ERR_ARG,
          "ar_strength -0.5 -> ERR_ARG");
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              s8.px.data(), 8, 8, d.data(), 4, 4, 1.5f, 1) == FDIT_OPT_ERR_ARG,
          "ar_strength 1.5 -> ERR_ARG");

    /* Overlapping src/dst buffers rejected (src [0,48) vs dst [16,208)). */
    std::vector<uint8_t> shared(512u, 0u);
    const uint8_t* o_src = shared.data(); /* 4x4 RGB8 = 48 B */
    float* o_dst = reinterpret_cast<float*>(shared.data() + 16u);
    CHECK(fdit_seedvr2_resize_mitchell_rgb8_to_f32(
              o_src, 4, 4, o_dst, 4, 4, 0.85f, 1) == FDIT_OPT_ERR_ARG,
          "overlapping src/dst -> ERR_ARG");
}

/* True palindromic ABBA timing: warm-up legacy, warm-up sol, then timed
 * legacy, sol, sol, legacy; each variant averaged over its two timed runs (/2). */
static void bench_case(int sw, int sh, int dw, int dh, float ar, int ll,
                       const char* tag) {
    const TestImg src = make_img(sw, sh, 777ull);
    std::vector<float> out;
    auto run_once = [&]() {
        out.assign(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3u, 0.0f);
        fdit_seedvr2_resize_mitchell_rgb8_to_f32(
            src.px.data(), sw, sh, out.data(), dw, dh, ar, ll);
    };
    set_legacy_env(true);  run_once(); /* warm-up legacy variant */
    set_legacy_env(false); run_once(); /* warm-up SoL variant */

    double l1 = 0.0, s1 = 0.0, s2 = 0.0, l2 = 0.0;
    set_legacy_env(true);
    double t0 = now_ms(); run_once(); l1 = now_ms() - t0;
    set_legacy_env(false);
    t0 = now_ms(); run_once(); s1 = now_ms() - t0;
    t0 = now_ms(); run_once(); s2 = now_ms() - t0;
    set_legacy_env(true);
    t0 = now_ms(); run_once(); l2 = now_ms() - t0;

    const double legacy_ms = (l1 + l2) / 2.0;
    const double sol_ms = (s1 + s2) / 2.0;
    const double speedup = (sol_ms > 0.0) ? (legacy_ms / sol_ms) : 0.0;
    std::printf("[bench] %s legacy_ms=%.3f sol_ms=%.3f speedup=%.3fx\n",
                tag, legacy_ms, sol_ms, speedup);
    CHECK(legacy_ms > 0.0 && sol_ms > 0.0, tag);
}

int main() {
    std::printf("== fdit-w32c mitchell resize SoL suite ==\n");

    contract_tests();

    /* a) Identity parity. */
    const TestImg id1 = make_img(193, 127, 11ull);
    parity_case(id1, 193, 127, 0.85f, 1, "identity 193x127");
    const TestImg id2 = make_img(1024, 1024, 22ull);
    parity_case(id2, 1024, 1024, 0.85f, 1, "identity 1024x1024");

    /* b) Upscale parity. */
    const TestImg up = make_img(256, 192, 33ull);
    parity_case(up, 640, 480, 0.85f, 1, "upscale 256x192->640x480 ll=1 ar=0.85");
    parity_case(up, 640, 480, 0.0f, 1, "upscale 256x192->640x480 ll=1 ar=0.0");
    parity_case(up, 640, 480, 1.0f, 0, "upscale 256x192->640x480 ll=0 ar=1.0");

    /* c) Downscale parity (odd dims!). */
    const TestImg dn = make_img(640, 480, 44ull);
    parity_case(dn, 257, 193, 0.85f, 1, "downscale 640x480->257x193 ll=1 ar=0.85");
    parity_case(dn, 257, 193, 0.5f, 0, "downscale 640x480->257x193 ll=0 ar=0.5");

    /* d) Extreme small parity. */
    const TestImg tiny_up = make_img(2, 2, 55ull);
    parity_case(tiny_up, 5, 7, 0.85f, 1, "tiny upscale 2x2->5x7");
    const TestImg tiny_dn = make_img(7, 5, 66ull);
    parity_case(tiny_dn, 2, 2, 0.85f, 1, "tiny downscale 7x5->2x2");

    /* Determinism: two consecutive SoL runs bit-identical. */
    {
        const TestImg det = make_img(333, 211, 77ull);
        std::vector<float> r1, r2;
        set_legacy_env(false);
        CHECK(run_resize(det, 333, 211, 0.85f, 1, r1) == FDIT_OPT_OK, "det run 1");
        CHECK(run_resize(det, 333, 211, 0.85f, 1, r2) == FDIT_OPT_OK, "det run 2");
        double max_abs = 1.0;
        CHECK(bit_parity(r1, r2, max_abs), "SoL determinism bits");
        CHECK(max_abs == 0.0, "SoL determinism max_abs == 0");
    }

    /* Env "0" explicitly selects the SoL path with bits identical to unset env. */
    {
        const TestImg z = make_img(160, 120, 88ull);
        std::vector<float> r_unset, r_zero;
        set_legacy_env(false); /* unset */
        CHECK(run_resize(z, 96, 72, 0.7f, 1, r_unset) == FDIT_OPT_OK, "env unset run");
        setenv("FDIT_SVR2_RESIZE_LEGACY", "0", 1);
        CHECK(run_resize(z, 96, 72, 0.7f, 1, r_zero) == FDIT_OPT_OK, "env \"0\" run");
        double max_abs = 1.0;
        CHECK(bit_parity(r_unset, r_zero, max_abs), "env unset == \"0\" bits");
        CHECK(max_abs == 0.0, "env unset == \"0\" max_abs == 0");
        unsetenv("FDIT_SVR2_RESIZE_LEGACY");
    }

    /* Palindromic ABBA benchmarks. */
    bench_case(1920, 1080, 3840, 2160, 0.85f, 1, "upscale 1920x1080->3840x2160 ll=1 ar=0.85");
    bench_case(3840, 2160, 1920, 1080, 0.85f, 1, "downscale 3840x2160->1920x1080 ll=1 ar=0.85");
    bench_case(3840, 2160, 3840, 2160, 0.85f, 1, "identity 3840x2160");

    std::printf("== %d checks, %d fails ==\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
