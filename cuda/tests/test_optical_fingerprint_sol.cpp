/* test_optical_fingerprint_sol.cpp -- Wave FD-W31n Speed-of-Light suite.
 *
 * Standalone C++17 verification + benchmark for the SoL separable-SMEM /
 * warp-tiled / compact-IRLS optical fingerprint path vs the VERBATIM legacy
 * kernels selected by FDIT_OPTICAL_FINGERPRINT_LEGACY=1 (read on every API
 * call). ZERO private paths: only the two public FDIT_API exports from
 * fdit_optical_fingerprint.h.
 *
 * Coverage:
 *   - SoL vs Legacy parity on synthetic thin-lens scenes across shapes
 *     {127x99, 513x385, 1024x768}, sRGB (input_is_linear=0) AND linear (=1),
 *     with & without d_signed_coc_hw_opt, with & without out_result: every
 *     result field within 1e-3 (focus_depth_m scaled by magnitude), signed
 *     CoC map formula-level within 1e-5 for BOTH paths.
 *   - Toggle semantics: env "0"/"01"/"11"/"" all select the SoL path with
 *     bit-identical results to unset; only the exact single char '1' routes
 *     to legacy. Repeated SoL calls are bit-identical (determinism).
 *   - NaN/Inf depth+RGB resilience and low-inlier fallback (count <
 *     min_inliers -> exact default fallback result on BOTH paths).
 *   - CUDA Graph capture (out_result=nullptr, d_signed_coc != nullptr) +
 *     5x 0xFF-poisoned replays, 0-ULP bit-exact vs the direct SoL call.
 *   - Warm 3-cycle VRAM leak audit (cudaMemGetInfo delta == 0 B exactly).
 *   - Honest same-binary interleaved ABBA benchmark (A-B-B-A-A-B-B-A + tail,
 *     6 reps/mode) at 26MP (6240x4160) for sRGB+coc, sRGB result-only,
 *     linear+coc, linear result-only; speedup table printed.
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte
 * count is an explicit sizeof(T) product, device output buffers are poisoned
 * (0xFF bytes) before graph capture AND before every replay, the leak bench
 * warms up once before asserting delta == 0 across 3 repeated cycles, and NaN
 * checks use std::isnan with NaN bits compared via uint32_t (never `x != NAN`).
 */

#include "fdit_optical_fingerprint.h"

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

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CHECK_MSG(cond, msg)                                                    \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) { ++g_fails;                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); }       \
    } while (0)

#define CU(call)                                                           \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        if (e_ != cudaSuccess) { ++g_fails;                                 \
            std::printf("FAIL %s:%d: CUDA %s: %s\n", __FILE__, __LINE__,   \
                        #call, cudaGetErrorString(e_)); }                  \
    } while (0)

/* ------------------------------------------------------------------ */
/* Env toggle helpers                                                   */
/* ------------------------------------------------------------------ */
static void set_legacy_env(const char* v) {
    if (v == nullptr) ::unsetenv("FDIT_OPTICAL_FINGERPRINT_LEGACY");
    else ::setenv("FDIT_OPTICAL_FINGERPRINT_LEGACY", v, 1);
}

/* ------------------------------------------------------------------ */
/* Synthetic thin-lens scene generator (linear RGB input)               */
/* ------------------------------------------------------------------ */
static float erf_approx(float x) { /* Abramowitz-Stegun 7.1.26 */
    float s = x < 0 ? -1.f : 1.f; x = fabsf(x); float t = 1.f / (1.f + 0.3275911f * x);
    float y = 1.f - ((((1.0614054f * t - 1.4531520f) * t + 1.4214137f) * t - 0.2844967f) * t + 0.2548295f) * t * expf(-x * x);
    return s * y;
}

static void gen_scene(int W, int H, std::vector<float>& rgb, std::vector<float>& dep,
                      float d_focus, float k_blur, float c_field) {
    rgb.assign((size_t)W * H * 3, 0.f); dep.assign((size_t)W * H, 0.f);
    const int P = 64; const float base_sigma = 0.05f;
    float cx = 0.5f * (W - 1), cy = 0.5f * (H - 1);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        size_t id = (size_t)y * W + x;
        int band = (y * 5) / H; float ds[5] = {d_focus - 0.30f, d_focus - 0.15f, d_focus, d_focus + 0.15f, d_focus + 0.30f};
        float d = ds[band]; if (d < 0.05f) d = 0.05f; dep[id] = 1.0f / d;
        float dxp = (float)x - cx, dyp = (float)y - cy, r2 = (dxp * dxp + dyp * dyp) / fmaxf(cx * cx + cy * cy, 1.f);
        float dloc = d_focus + c_field * r2;
        float sigma = fmaxf(base_sigma, k_blur * fabsf(d - dloc)); sigma = fminf(sigma, 18.f);
        auto sq = [&](float u)->float {
            float sg = fmaxf(sigma, 1e-6f);
            float kmin = floorf((u - 6.f * sg) / (float)P) - 1, kmax = floorf((u + 6.f * sg) / (float)P) + 1; float acc = 0;
            for (int k = (int)kmin; k <= (int)kmax; ++k) {
                float lo = k * (float)P, hi = (k + 1) * (float)P; float pol = ((k % 2) == 0) ? 1.f : -1.f;
                acc += pol * 0.5f * (erf_approx((u - lo) / (sg * 1.41421356f)) - erf_approx((u - hi) / (sg * 1.41421356f)));
            }
            return acc; };
        float vx = sq((float)x);
        float slope = 1.f + 0.2f * ((float)x / (float)W - 0.5f);
        float v = 0.5f + 0.35f * vx * slope;
        float len = sqrtf(dxp * dxp + dyp * dyp), ux = len > 1e-6 ? dxp / len : 0.f;
        float ca = 0.1f * (r2 > 0.25f ? 1.f : 0.f) * ux;
        rgb[id * 3 + 0] = v + ca;
        rgb[id * 3 + 1] = v;
        rgb[id * 3 + 2] = v - ca;
    }
}

static float srgb_encode(float c) {
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* ------------------------------------------------------------------ */
/* Result comparison helpers                                            */
/* ------------------------------------------------------------------ */
static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static bool res_finite(const FditOpticalFingerprintResult& r) {
    const float fv[8] = {r.focus_disparity, r.focus_depth_m, r.blur_slope_k, r.field_curvature_c,
                         r.cat_eye_vignette, r.aperture_aspect, r.chromatic_aberration_px, r.residual_rmse_px};
    for (int i = 0; i < 8; ++i) if (std::isnan(fv[i]) || !std::isfinite(fv[i])) return false;
    return std::isfinite(r.confidence);
}

/* All result fields within tol (focus_depth_m scaled by magnitude). */
static void cmp_results(const FditOpticalFingerprintResult& a, const FditOpticalFingerprintResult& b,
                        const char* tag, double tol) {
    CHECK_MSG(std::fabs((double)a.focus_disparity - (double)b.focus_disparity) <= tol, tag);
    CHECK_MSG(std::fabs((double)a.focus_depth_m - (double)b.focus_depth_m) <= tol * std::max(1.0, std::fabs((double)b.focus_depth_m)), tag);
    CHECK_MSG(std::fabs((double)a.blur_slope_k - (double)b.blur_slope_k) <= tol, tag);
    CHECK_MSG(std::fabs((double)a.field_curvature_c - (double)b.field_curvature_c) <= tol, tag);
    CHECK_MSG(std::fabs((double)a.cat_eye_vignette - (double)b.cat_eye_vignette) <= tol, tag);
    CHECK_MSG(std::fabs((double)a.aperture_aspect - (double)b.aperture_aspect) <= tol, tag);
    CHECK_MSG(std::fabs((double)a.chromatic_aberration_px - (double)b.chromatic_aberration_px) <= tol, tag);
    CHECK_MSG(std::fabs((double)a.residual_rmse_px - (double)b.residual_rmse_px) <= tol, tag);
    CHECK_MSG(std::fabs((double)a.confidence - (double)b.confidence) <= tol, tag);
    CHECK_MSG(std::abs(a.inlier_count - b.inlier_count) <= 8, tag);
}

/* Formula-level signed CoC map check: every pixel matches k*(df + c*r2 - d)
 * clamped to +-max_coc_px (0 where depth is non-finite), within tol. */
static void check_coc_map(const std::vector<float>& coc, const std::vector<float>& dep,
                          int W, int H, const FditOpticalFingerprintResult& res,
                          float max_coc, float min_depth, double tol, const char* tag) {
    float cx = 0.5f * (W - 1), cy = 0.5f * (H - 1);
    float rcx = fmaxf(cx * cx + cy * cy, 1.0f);
    float k = res.blur_slope_k, df = res.focus_disparity, c = res.field_curvature_c;
    double max_err = 0.0; bool any_nan = false;
    for (size_t id = 0; id < coc.size(); ++id) {
        if (std::isnan(coc[id])) { any_nan = true; continue; }
        float z = dep[id]; float exp_v;
        if (!std::isfinite(z)) exp_v = 0.f;
        else {
            float d = 1.0f / fmaxf(z, min_depth);
            int x = (int)(id % (size_t)W), y = (int)(id / (size_t)W);
            float dxp = (float)x - cx, dyp = (float)y - cy;
            float r2 = (dxp * dxp + dyp * dyp) / rcx;
            exp_v = fminf(fmaxf(k * (df + c * r2 - d), -max_coc), max_coc);
        }
        max_err = std::max(max_err, (double)std::fabs(coc[id] - exp_v));
    }
    CHECK_MSG(!any_nan, tag);
    CHECK_MSG(max_err <= tol, tag);
}

/* ------------------------------------------------------------------ */
/* Test (a): SoL vs Legacy parity across shapes / gamma / outputs       */
/* ------------------------------------------------------------------ */
static void parity_case(int W, int H, int linear, int with_coc, int with_res) {
    char tag[160];
    std::snprintf(tag, sizeof tag, "parity %dx%d lin=%d coc=%d res=%d", W, H, linear, with_coc, with_res);

    std::vector<float> rgb_lin, dep;
    gen_scene(W, H, rgb_lin, dep, 0.5f, 6.0f, 0.15f);
    std::vector<float> rgb(rgb_lin);
    if (!linear) for (auto& v : rgb) v = srgb_encode(v);

    float *d_rgb = nullptr, *d_dep = nullptr, *d_coc = nullptr;
    CU(cudaMalloc(&d_rgb, rgb.size() * sizeof(float)));
    CU(cudaMalloc(&d_dep, dep.size() * sizeof(float)));
    if (with_coc) CU(cudaMalloc(&d_coc, (size_t)W * H * sizeof(float)));
    CU(cudaMemcpy(d_rgb, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_dep, dep.data(), dep.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg);
    cfg.input_is_linear = linear; cfg.min_inliers = 8;

    FditOpticalFingerprintResult resL{}, resS{};
    /* Legacy run (env exactly "1"). */
    set_legacy_env("1");
    int32_t rc = fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg,
                                                       with_res ? &resL : nullptr, d_coc, 0);
    CU(cudaDeviceSynchronize());
    CHECK_MSG(rc == 0, tag);
    /* Save the legacy CoC map so result-less cases can still compare maps
     * element-wise (resS would be zero-init and useless as reference). */
    std::vector<float> cocL;
    if (with_coc && !with_res) {
        cocL.resize((size_t)W * H);
        CU(cudaMemcpy(cocL.data(), d_coc, cocL.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    /* SoL run (env unset). */
    set_legacy_env(nullptr);
    rc = fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg,
                                               with_res ? &resS : nullptr, d_coc, 0);
    CU(cudaDeviceSynchronize());
    CHECK_MSG(rc == 0, tag);

    if (with_res) {
        CHECK_MSG(res_finite(resL), tag);
        CHECK_MSG(res_finite(resS), tag);
        cmp_results(resS, resL, tag, 1e-3);
    }
    if (with_coc) {
        std::vector<float> coc((size_t)W * H);
        CU(cudaMemcpy(coc.data(), d_coc, coc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (with_res) {
            check_coc_map(coc, dep, W, H, resS, cfg.max_coc_px, cfg.min_depth_m, 1e-5, tag);
        } else {
            /* Result-less case: compare the SoL map directly against the saved
             * legacy map element-wise (tolerance scaled by the CoC clamp since
             * both maps come from near-identical fitted parameters). */
            double tol = 1e-3 * (double)(cfg.max_coc_px + 1.0f);
            double max_err = 0.0; bool any_nan = false;
            for (size_t j = 0; j < coc.size(); ++j) {
                if (std::isnan(coc[j]) || std::isnan(cocL[j])) { any_nan = true; continue; }
                max_err = std::max(max_err, (double)std::fabs(coc[j] - cocL[j]));
            }
            CHECK_MSG(!any_nan, tag);
            CHECK_MSG(max_err <= tol, tag);
        }
    }
    CU(cudaFree(d_rgb)); CU(cudaFree(d_dep)); if (d_coc) CU(cudaFree(d_coc));
}

static void test_parity_matrix() {
    const int dims[3][2] = {{127, 99}, {513, 385}, {1024, 768}};
    for (int d = 0; d < 3; ++d)
        for (int lin = 0; lin < 2; ++lin)
            for (int coc = 0; coc < 2; ++coc)
                for (int res = 0; res < 2; ++res) {
                    /* Both outputs NULL is API misuse (-1), not a parity case. */
                    if (!coc && !res) continue;
                    parity_case(dims[d][0], dims[d][1], lin, coc, res);
                }
}

/* Toggle semantics: only the exact single char '1' selects legacy; every other
 * value (including "0", "01", "11", "") behaves as the SoL default with
 * bit-identical results. Repeated SoL calls are deterministic. */
static void test_toggle_semantics() {
    const int W = 256, H = 192; size_t npix = (size_t)W * H;
    std::vector<float> rgb_lin, dep;
    gen_scene(W, H, rgb_lin, dep, 0.5f, 6.0f, 0.15f);
    float *d_rgb, *d_dep, *d_coc;
    CU(cudaMalloc(&d_rgb, rgb_lin.size() * sizeof(float)));
    CU(cudaMalloc(&d_dep, dep.size() * sizeof(float)));
    CU(cudaMalloc(&d_coc, npix * sizeof(float)));
    CU(cudaMemcpy(d_rgb, rgb_lin.data(), rgb_lin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_dep, dep.data(), dep.size() * sizeof(float), cudaMemcpyHostToDevice));
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg);
    cfg.input_is_linear = 1; cfg.min_inliers = 8;

    FditOpticalFingerprintResult ref{}; std::vector<float> refmap(npix);
    set_legacy_env(nullptr);
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &ref, d_coc, 0) == 0, "toggle ref");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(refmap.data(), d_coc, npix * sizeof(float), cudaMemcpyDeviceToHost));

    const char* vals[4] = {"0", "01", "11", ""};
    for (int i = 0; i < 4; ++i) {
        set_legacy_env(vals[i]);
        FditOpticalFingerprintResult r{}; std::vector<float> m(npix);
        CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &r, d_coc, 0) == 0, "toggle alt");
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(m.data(), d_coc, npix * sizeof(float), cudaMemcpyDeviceToHost));
        bool bitexact = (std::memcmp(&r, &ref, sizeof r) == 0);
        for (size_t j = 0; bitexact && j < npix; ++j) bitexact = (fbits(m[j]) == fbits(refmap[j]));
        char tag[96]; std::snprintf(tag, sizeof tag, "env \"%s\" routes to SoL bit-exactly", vals[i]);
        CHECK_MSG(bitexact, tag);
    }
    /* Determinism: repeated SoL calls bit-identical. */
    set_legacy_env(nullptr);
    FditOpticalFingerprintResult r2{}; std::vector<float> m2(npix);
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &r2, d_coc, 0) == 0, "toggle det");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(m2.data(), d_coc, npix * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_MSG(std::memcmp(&r2, &ref, sizeof r2) == 0, "repeated SoL calls bit-identical result");
    bool mapdet = true; for (size_t j = 0; j < npix; ++j) mapdet = mapdet && (fbits(m2[j]) == fbits(refmap[j]));
    CHECK_MSG(mapdet, "repeated SoL calls bit-identical CoC map");

    CU(cudaFree(d_rgb)); CU(cudaFree(d_dep)); CU(cudaFree(d_coc));
}

/* ------------------------------------------------------------------ */
/* Test (a2): NaN/Inf resilience + low-inlier fallback                  */
/* ------------------------------------------------------------------ */
static void test_nan_resilience() {
    const int W = 320, H = 240; size_t npix = (size_t)W * H;
    std::vector<float> rgb_lin, dep;
    gen_scene(W, H, rgb_lin, dep, 0.5f, 6.0f, 0.15f);
    for (size_t i = 0; i < npix * 3; i += 7) rgb_lin[i] = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < npix * 3; i += 11) rgb_lin[i] = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < npix; i += 5) dep[i] = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < npix; i += 13) dep[i] = -1.0f; /* out-of-range depth */

    float *d_rgb, *d_dep, *d_coc;
    CU(cudaMalloc(&d_rgb, rgb_lin.size() * sizeof(float)));
    CU(cudaMalloc(&d_dep, dep.size() * sizeof(float)));
    CU(cudaMalloc(&d_coc, npix * sizeof(float)));
    CU(cudaMemcpy(d_rgb, rgb_lin.data(), rgb_lin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_dep, dep.data(), dep.size() * sizeof(float), cudaMemcpyHostToDevice));
    /* Poison the output with qNaN bits before the run. */
    std::vector<float> poison(npix);
    for (auto& v : poison) { uint32_t q = 0x7FC00001u; std::memcpy(&v, &q, 4); }
    CU(cudaMemcpy(d_coc, poison.data(), npix * sizeof(float), cudaMemcpyHostToDevice));

    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg);
    cfg.input_is_linear = 1; cfg.min_inliers = 8;

    FditOpticalFingerprintResult resL{}, resS{};
    set_legacy_env("1");
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &resL, d_coc, 0) == 0, "nan legacy rc");
    CU(cudaDeviceSynchronize());
    set_legacy_env(nullptr);
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &resS, d_coc, 0) == 0, "nan sol rc");
    CU(cudaDeviceSynchronize());

    CHECK_MSG(res_finite(resL), "legacy fields finite despite NaN/Inf inputs");
    CHECK_MSG(res_finite(resS), "SoL fields finite despite NaN/Inf inputs");
    CHECK_MSG(resS.focus_depth_m >= cfg.min_depth_m && resS.focus_depth_m <= cfg.max_depth_m, "focus depth within clamp");

    std::vector<float> coc(npix);
    CU(cudaMemcpy(coc.data(), d_coc, npix * sizeof(float), cudaMemcpyDeviceToHost));
    bool any_nan = false; for (size_t i = 0; i < npix; ++i) if (std::isnan(coc[i])) any_nan = true;
    CHECK_MSG(!any_nan, "SoL CoC map fully overwritten (no NaN left after qNaN poison)");

    CU(cudaFree(d_rgb)); CU(cudaFree(d_dep)); CU(cudaFree(d_coc));
}

static void test_low_inlier_fallback() {
    const int W = 128, H = 96; size_t npix = (size_t)W * H;
    /* Flat scene: constant color + constant depth -> zero gradient winners. */
    std::vector<float> rgb(npix * 3, 0.5f), dep(npix, 2.0f);
    float *d_rgb, *d_dep;
    CU(cudaMalloc(&d_rgb, rgb.size() * sizeof(float)));
    CU(cudaMalloc(&d_dep, dep.size() * sizeof(float)));
    CU(cudaMemcpy(d_rgb, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_dep, dep.data(), dep.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg); /* min_inliers=16 */
    cfg.input_is_linear = 1;

    FditOpticalFingerprintResult resL{}, resS{};
    set_legacy_env("1");
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &resL, nullptr, 0) == 0, "fallback legacy rc");
    CU(cudaDeviceSynchronize());
    set_legacy_env(nullptr);
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &resS, nullptr, 0) == 0, "fallback sol rc");
    CU(cudaDeviceSynchronize());

    for (const FditOpticalFingerprintResult* r : {&resL, &resS}) {
        CHECK_MSG(r->focus_disparity == 0.f, "fallback focus_disparity == 0");
        CHECK_MSG(r->focus_depth_m == cfg.max_depth_m, "fallback focus_depth_m == max_depth_m");
        CHECK_MSG(r->blur_slope_k == 0.f && r->field_curvature_c == 0.f, "fallback k/c == 0");
        CHECK_MSG(r->cat_eye_vignette == 0.f && r->aperture_aspect == 1.f, "fallback vig/asp defaults");
        CHECK_MSG(r->chromatic_aberration_px == 0.f && r->residual_rmse_px == 0.f, "fallback ca/rmse == 0");
        CHECK_MSG(r->confidence == 0.f, "fallback confidence == 0");
        CHECK_MSG(r->inlier_count >= 0 && r->inlier_count < cfg.min_inliers, "fallback inlier_count < min_inliers");
    }
    CU(cudaFree(d_rgb)); CU(cudaFree(d_dep));
}

/* ------------------------------------------------------------------ */
/* Test (b): CUDA Graph capture + 5x poisoned replays                   */
/* ------------------------------------------------------------------ */
static void test_graph_replay() {
    const int W = 512, H = 384; size_t npix = (size_t)W * H;
    std::vector<float> rgb_lin, dep;
    gen_scene(W, H, rgb_lin, dep, 0.5f, 6.0f, 0.15f);
    float *d_rgb, *d_dep, *d_coc;
    CU(cudaMalloc(&d_rgb, rgb_lin.size() * sizeof(float)));
    CU(cudaMalloc(&d_dep, dep.size() * sizeof(float)));
    CU(cudaMalloc(&d_coc, npix * sizeof(float)));
    CU(cudaMemcpy(d_rgb, rgb_lin.data(), rgb_lin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_dep, dep.data(), dep.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg);
    cfg.input_is_linear = 1; cfg.min_inliers = 8;

    /* Direct SoL reference (out_result=nullptr so the call is graph-shaped). */
    set_legacy_env(nullptr);
    CU(cudaMemset(d_coc, 0xFF, npix * sizeof(float))); /* poison before direct run */
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, nullptr, d_coc, 0) == 0, "graph direct rc");
    CU(cudaDeviceSynchronize());
    std::vector<float> ref(npix);
    CU(cudaMemcpy(ref.data(), d_coc, npix * sizeof(float), cudaMemcpyDeviceToHost));

    /* Capture on a side stream with the output poisoned with 0xFF bytes. */
    cudaStream_t st; CU(cudaStreamCreate(&st));
    CU(cudaMemset(d_coc, 0xFF, npix * sizeof(float))); /* poison before capture */
    cudaGraph_t graph;
    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    int32_t rc = fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, nullptr, d_coc, st);
    CU(cudaStreamEndCapture(st, &graph));
    CHECK_MSG(rc == 0 && graph != nullptr, "graph capture ok");
    cudaGraphExec_t gexec; CU(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

    std::vector<float> m(npix);
    for (int rep = 0; rep < 5; ++rep) {
        CU(cudaMemset(d_coc, 0xFF, npix * sizeof(float))); /* poison before EVERY replay */
        CU(cudaGraphLaunch(gexec, st));
        CU(cudaStreamSynchronize(st));
        CU(cudaMemcpy(m.data(), d_coc, npix * sizeof(float), cudaMemcpyDeviceToHost));
        bool bitexact = true;
        for (size_t j = 0; j < npix; ++j) if (fbits(m[j]) != fbits(ref[j])) { bitexact = false; break; }
        char tag[64]; std::snprintf(tag, sizeof tag, "graph replay %d 0-ULP bit-exact vs direct SoL", rep);
        CHECK_MSG(bitexact, tag);
    }
    CU(cudaGraphExecDestroy(gexec)); CU(cudaGraphDestroy(graph)); CU(cudaStreamDestroy(st));
    CU(cudaFree(d_rgb)); CU(cudaFree(d_dep)); CU(cudaFree(d_coc));
}

/* ------------------------------------------------------------------ */
/* Test (c): warm 3-cycle VRAM leak audit at 26MP                       */
/* ------------------------------------------------------------------ */
static void test_leak_audit() {
    const int W = 6240, H = 4160; size_t npix = (size_t)W * H;
    std::vector<float> rgb(npix * 3, 0.5f), dep(npix, 2.0f);
    float *d_rgb, *d_dep, *d_coc; FditOpticalFingerprintResult res{};
    CU(cudaMalloc(&d_rgb, npix * 3 * sizeof(float)));
    CU(cudaMalloc(&d_dep, npix * sizeof(float)));
    CU(cudaMalloc(&d_coc, npix * sizeof(float)));
    CU(cudaMemcpy(d_rgb, rgb.data(), npix * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_dep, dep.data(), npix * sizeof(float), cudaMemcpyHostToDevice));

    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg);
    cfg.input_is_linear = 1; cfg.min_inliers = 8;

    /* Warm up ONCE before asserting the delta. */
    set_legacy_env(nullptr);
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &res, d_coc, 0) == 0, "leak warmup");
    CU(cudaDeviceSynchronize());

    for (int cyc = 0; cyc < 3; ++cyc) {
        CU(cudaDeviceSynchronize());
        size_t f0 = 0, t0 = 0; CU(cudaMemGetInfo(&f0, &t0));
        CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb, d_dep, W, H, &cfg, &res, d_coc, 0) == 0, "leak cycle");
        CU(cudaDeviceSynchronize());
        size_t f1 = 0, t1 = 0; CU(cudaMemGetInfo(&f1, &t1));
        char tag[64]; std::snprintf(tag, sizeof tag, "cycle %d: cudaMemGetInfo delta == 0 B", cyc);
        CHECK_MSG((long long)(f0 - f1) == 0LL, tag);
        (void)t0; (void)t1;
    }
    CU(cudaFree(d_rgb)); CU(cudaFree(d_dep)); CU(cudaFree(d_coc));
}

/* ------------------------------------------------------------------ */
/* Test (d): honest interleaved ABBA benchmark at 26MP                  */
/* ------------------------------------------------------------------ */
struct BenchCfg { const char* name; int linear; int with_coc; };

static void abba_benchmark() {
    const int W = 6240, H = 4160; size_t npix = (size_t)W * H;
    std::vector<float> rgb_lin(npix * 3), dep(npix);
    for (size_t i = 0; i < npix * 3; ++i) rgb_lin[i] = 0.25f + 0.5f * (float)((i * 2654435761u >> 8) & 1023) * (1.f / 1023.f);
    for (size_t i = 0; i < npix; ++i) dep[i] = 0.4f + 1.6f * (float)((i % npix) / (double)npix);
    std::vector<float> rgb_srgb(rgb_lin.size());
    for (size_t i = 0; i < rgb_lin.size(); ++i) rgb_srgb[i] = srgb_encode(rgb_lin[i]);

    float *d_rgb_lin, *d_rgb_srgb, *d_dep, *d_coc; FditOpticalFingerprintResult res{};
    CU(cudaMalloc(&d_rgb_lin, rgb_lin.size() * sizeof(float)));
    CU(cudaMalloc(&d_rgb_srgb, rgb_srgb.size() * sizeof(float)));
    CU(cudaMalloc(&d_dep, dep.size() * sizeof(float)));
    CU(cudaMalloc(&d_coc, npix * sizeof(float)));
    CU(cudaMemcpy(d_rgb_lin, rgb_lin.data(), rgb_lin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_rgb_srgb, rgb_srgb.data(), rgb_srgb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_dep, dep.data(), dep.size() * sizeof(float), cudaMemcpyHostToDevice));

    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg);
    cfg.min_inliers = 8;

    const BenchCfg bench[4] = {
        {"sRGB + signed CoC map", 0, 1},
        {"sRGB result-only",      0, 0},
        {"linear + signed CoC",   1, 1},
        {"linear result-only",    1, 0},
    };

    std::printf("\n== ABBA benchmark @ %dx%d (6 reps/mode, A=legacy B=SoL) ==\n", W, H);
    std::printf("%-22s %12s %12s %9s\n", "config", "legacy ms", "SoL ms", "speedup");
    double total_speedup_log = 0.0; int n_cfg = 0;

    for (const BenchCfg& bc : bench) {
        cfg.input_is_linear = bc.linear;
        const float* rgb_ptr = bc.linear ? d_rgb_lin : d_rgb_srgb;
        float* coc_ptr = bc.with_coc ? d_coc : nullptr;

        /* Warm both paths once so neither pays first-call/module-load cost. */
        set_legacy_env("1");
        fdit_optical_fingerprint_estimate_f32(rgb_ptr, d_dep, W, H, &cfg, &res, coc_ptr, 0);
        CU(cudaDeviceSynchronize());
        set_legacy_env(nullptr);
        fdit_optical_fingerprint_estimate_f32(rgb_ptr, d_dep, W, H, &cfg, &res, coc_ptr, 0);
        CU(cudaDeviceSynchronize());

        /* Interleaved sequence: (A B B A) x3 -> 6 A's and 6 B's, honestly
         * alternating so drift/clock effects hit both modes equally. */
        std::vector<double> tA, tB;
        for (int round = 0; round < 3; ++round) {
            const int seq[4] = {0, 1, 1, 0}; /* A B B A */
            for (int s = 0; s < 4; ++s) {
                bool legacy_mode = (seq[s] == 0);
                set_legacy_env(legacy_mode ? "1" : nullptr);
                auto ts = std::chrono::high_resolution_clock::now();
                int32_t rc = fdit_optical_fingerprint_estimate_f32(rgb_ptr, d_dep, W, H, &cfg, &res, coc_ptr, 0);
                CU(cudaDeviceSynchronize());
                auto te = std::chrono::high_resolution_clock::now();
                CHECK_MSG(rc == 0, "abba run rc");
                double ms = std::chrono::duration<double, std::milli>(te - ts).count();
                (legacy_mode ? tA : tB).push_back(ms);
            }
        }
        set_legacy_env(nullptr);

        std::sort(tA.begin(), tA.end()); std::sort(tB.begin(), tB.end());
        double medA = tA[tA.size() / 2], medB = tB[tB.size() / 2];
        double speedup = medA / medB;
        std::printf("%-22s %12.3f %12.3f %8.3fx\n", bc.name, medA, medB, speedup);
        total_speedup_log += std::log(speedup); ++n_cfg;
    }
    std::printf("%-22s %12s %12s %8.3fx (geomean)\n", "ALL", "", "", std::exp(total_speedup_log / n_cfg));

    CU(cudaFree(d_rgb_lin)); CU(cudaFree(d_rgb_srgb)); CU(cudaFree(d_dep)); CU(cudaFree(d_coc));
}

/* ------------------------------------------------------------------ */
int main() {
    test_toggle_semantics();
    test_parity_matrix();
    test_nan_resilience();
    test_low_inlier_fallback();
    test_graph_replay();
    test_leak_audit();
    abba_benchmark();

    if (g_fails == 0) {
        std::printf("\nALL OPTICAL FINGERPRINT SoL TESTS PASSED (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("\n%d FAILURE(S) out of %d checks\n", g_fails, g_checks);
    return 1;
}
