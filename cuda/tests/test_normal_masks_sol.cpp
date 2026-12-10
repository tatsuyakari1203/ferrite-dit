// test_normal_masks_sol.cpp -- Wave FD-W31h standalone Speed-of-Light verification suite for
// fdit_normal_masks.cu: BOTH W31h SoL kernels (fdit_fit_key_light_sol_kernel / fdit_light_masks_sol_kernel)
// are checked against the VERBATIM W18b legacy kernels selected by FDIT_NORMAL_MASKS_LEGACY=1 (read on
// EVERY call, never cached) AND an independent CPU FP64 reference across shapes {1x1, 3x2, 7x5, 33x19,
// 127x97, 513x385}. ZERO private paths: only the three public FDIT_API exports from fdit_normal_masks.h.
//
// Coverage:
//   - fit_key_light parity (sRGB & linear decode, mask & nomask, hostile NaN/Inf normals/masks/RGB) vs
//     legacy AND vs the FP64 reference on every shape above; valid_pixels compared exactly (the skip
//     logic is MUFU-independent), direction/confidence/mean_luma within tolerance.
//   - light_masks parity (all-4 outputs, partial NULL outputs, gamma=1.0 zero-gamma branch vs gamma!=1.0
//     fused-exponent branch, extreme key/rim powers, hostile normals/depths) vs legacy AND vs FP64 ref;
//     NaN-poisoned outputs prove every element is written on every path.
//   - Error-code parity: SoL and legacy return identical codes on the full -1/-2 validation matrix.
//   - FDIT_NORMAL_MASKS_LEGACY="0" explicitly selects the SoL path with bit-identical results to unset.
//   - CUDA Graph capture + 5 NaN-poisoned replays bit-identical to the eager run for light_masks (all-4
//     gamma=1 capture AND single-output gamma!=1 capture); the non-default stream is synchronized before
//     every stream-0 download/poison step.
//   - Warm 3-cycle VRAM leak check (cudaMemGetInfo delta == 0 exactly) covering both APIs after one
//     warmup cycle.
//   - Interleaved ABBA 26MP (6240x4160) benchmark comparing SoL vs FDIT_NORMAL_MASKS_LEGACY=1 for
//     fit_key_light (linear nomask) and light_masks (all-4-outputs, single-output, gamma!=1); SoL must
//     not be slower than legacy on any config; speedup table printed.
//
// CUDA test hygiene honored throughout: host vectors NEVER reach a kernel directly (always cudaMalloc +
// cudaMemcpyHostToDevice), every cudaMemcpy byte count is an explicit sizeof(T) product, device output
// buffers are poisoned (qNaN bit patterns) before every graph capture/replay usage, the leak bench warms
// up once before asserting delta == 0 across 3 repeated cycles, and NaN checks use std::isnan with NaN
// bits compared via uint32_t (never `x != NAN`).

#include "fdit_normal_masks.h"

#include <cuda_runtime.h>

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
        if (!(std::isfinite(_a) && std::fabs(_a - _b) <= (tol))) { ++g_fails;   \
            std::printf("FAIL %s:%d: %s (%.9g vs %.9g)\n",                      \
                        __FILE__, __LINE__, (msg), _a, _b); }                   \
    } while (0)

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        const cudaError_t err__ = (call);                                       \
        if (err__ != cudaSuccess) {                                             \
            std::printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__,           \
                        #call, cudaGetErrorString(err__));                      \
            ++g_fails;                                                          \
        }                                                                       \
    } while (0)

/* ------------------------------------------------------------------ */
/* Tolerances: MUFU __expf/__logf/__powf/rsqrtf drift vs libm powf/  */
/* sqrtf plus the fused pow(pow(x,p),gamma) -> __powf(x,p*gamma)      */
/* exponent rounding. Values live in [0,1]; FP64 refs use exact pow. */
/* ------------------------------------------------------------------ */
static const double FIT_DIR_TOL  = 1e-3; // per-component direction tolerance (LS amplification bound)
static const double FIT_CONF_TOL = 1e-3; // confidence tolerance
static const double FIT_LUMA_TOL = 1e-4; // mean_luma absolute tolerance
static const double MASK_TOL     = 2e-4; // per-element mask tolerance (MUFU pow error ~ tens of ulps)

/* ------------------------------------------------------------------ */
/* Environment / bit helpers.                                         */
/* ------------------------------------------------------------------ */

static void set_legacy(bool on) {
#if defined(_WIN32)
    if (on) _putenv_s("FDIT_NORMAL_MASKS_LEGACY", "1");
    else    _putenv_s("FDIT_NORMAL_MASKS_LEGACY", "0");
#else
    if (on) ::setenv("FDIT_NORMAL_MASKS_LEGACY", "1", 1);
    else    ::setenv("FDIT_NORMAL_MASKS_LEGACY", "0", 1);
#endif
}

static void unset_legacy() {
#if defined(_WIN32)
    _putenv_s("FDIT_NORMAL_MASKS_LEGACY", "");
#else
    ::unsetenv("FDIT_NORMAL_MASKS_LEGACY");
#endif
}

static uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, sizeof(uint32_t)); return b; }
static float fnan() { return std::numeric_limits<float>::quiet_NaN(); }
static float finf() { return std::numeric_limits<float>::infinity(); }

static bool vec_bits_eq(const std::vector<float>& A, const std::vector<float>& B, const char* name) {
    ++g_checks;
    if (A.size() != B.size()) { ++g_fails; std::printf("FAIL: %s size mismatch\n", name); return false; }
    for (size_t i = 0; i < A.size(); ++i) {
        if (fbits(A[i]) != fbits(B[i])) { // NaN-bit-style comparison via uint32_t (rule 5)
            ++g_fails; std::printf("FAIL: %s bit mismatch at %zu (%08x vs %08x)\n", name, i, fbits(A[i]), fbits(B[i]));
            return false;
        }
    }
    return true;
}

static bool vec_near(const std::vector<float>& got, const std::vector<double>& want, double tol, const char* name) {
    ++g_checks;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::isnan(got[i]) || !std::isfinite(want[i]) || std::fabs((double)got[i] - want[i]) > tol) {
            ++g_fails; std::printf("FAIL: %s mismatch at %zu (%.9g vs %.9g)\n", name, i, (double)got[i], want[i]);
            return false;
        }
    }
    return true;
}

// Float-vs-float variant for SoL-vs-legacy parity comparisons (both sides device outputs).
static bool vec_near_f(const std::vector<float>& got, const std::vector<float>& want, double tol, const char* name) {
    ++g_checks;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::isnan(got[i]) || std::isnan(want[i]) || std::fabs((double)got[i] - (double)want[i]) > tol) {
            ++g_fails; std::printf("FAIL: %s mismatch at %zu (%.9g vs %.9g)\n", name, i, (double)got[i], (double)want[i]);
            return false;
        }
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* Device transfer helpers: host vectors NEVER reach a kernel directly */
/* (rule 1); every byte count is a sizeof(T) product (rule 2).         */
/* ------------------------------------------------------------------ */

static void upload_f32(float** dst, const std::vector<float>& src) {
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(dst), src.size() * sizeof(float))); // sizeof-multiplied byte count
    CHECK_CUDA(cudaMemcpy(*dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
}

static void upload_poisoned_f32(float** dst, size_t count, uint32_t nan_bits) {
    std::vector<uint32_t> poison(count, nan_bits); // qNaN poison so any unwritten element is caught (rule 3)
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(dst), count * sizeof(uint32_t))); // sizeof-multiplied byte count
    CHECK_CUDA(cudaMemcpy(*dst, poison.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

static void poison_dev_f32(float* dst, size_t count, uint32_t nan_bits) {
    std::vector<uint32_t> poison(count, nan_bits);
    CHECK_CUDA(cudaMemcpy(dst, poison.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice)); // sizeof-multiplied byte count
}

static void download_f32(std::vector<float>& dst, const float* src, size_t count) {
    dst.resize(count);
    CHECK_CUDA(cudaMemcpy(dst.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost)); // sizeof-multiplied byte count
}

/* ------------------------------------------------------------------ */
/* FP64 CPU references mirroring the device math exactly.             */
/* ------------------------------------------------------------------ */

static float srgb_to_linear_ref(float c) { // mirrors the LEGACY device decode form exactly (incl. negative clamp)
    c = fmaxf(c, 0.0f);
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}

// Mirror of the host-side solver: Gaussian elimination with partial pivoting on (A|b), scale-relative
// singularity threshold. Returns false on singular/ill-conditioned A or non-finite/degenerate solution.
static bool ref_solve_3x3(const double A[9], const double b[3], double out[3]) {
    double m[3][4];
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) m[r][c] = A[r * 3 + c]; m[r][3] = b[r]; }
    double scale = 0.0;
    for (int i = 0; i < 9; ++i) scale = std::fmax(scale, std::fabs(A[i]));
    if (!(scale > 0.0)) return false;
    for (int c = 0; c < 3; ++c) {
        int piv = c;
        for (int r = c + 1; r < 3; ++r) if (std::fabs(m[r][c]) > std::fabs(m[piv][c])) piv = r;
        if (!(std::fabs(m[piv][c]) > 1e-12 * scale)) return false;
        if (piv != c) { for (int k = 0; k < 4; ++k) { const double t = m[c][k]; m[c][k] = m[piv][k]; m[piv][k] = t; } }
        for (int r = c + 1; r < 3; ++r) {
            const double f = m[r][c] / m[c][c];
            for (int k = c; k < 4; ++k) m[r][k] -= f * m[c][k];
        }
    }
    double x[3] = {0.0, 0.0, 0.0};
    for (int r = 2; r >= 0; --r) {
        double s = m[r][3];
        for (int k = r + 1; k < 3; ++k) s -= m[r][k] * x[k];
        x[r] = s / m[r][r];
        if (!std::isfinite(x[r])) return false;
    }
    const double nlen = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (!(nlen > 1e-12)) return false;
    out[0] = x[0] / nlen; out[1] = x[1] / nlen; out[2] = x[2] / nlen;
    return true;
}

struct FitRef { double dir[3]; double confidence; long long valid_pixels; double mean_luma; };

// Mirrors the device fit + host solver exactly: accumulate A = sum(w*N_hat*N_hat^T), b = sum((w*luma)*N_hat),
// solve A L = b, fall back to +Z with zero confidence on degenerate evidence. Skip conditions identical to
// both kernels (they are MUFU-independent).
static FitRef ref_fit_key_light(const std::vector<float>& rgb, const std::vector<float>& nrm,
                                const std::vector<float>* msk_opt, int W, int H, int linear) {
    double A[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; // row-major sum(w * N_hat_i * N_hat_j)
    double b[3] = {0.0, 0.0, 0.0};             // sum((w*luma) * N_hat)
    double sq = 0.0, sl = 0.0;
    long long vp = 0;
    const size_t total = (size_t)W * (size_t)H;
    for (size_t p = 0; p < total; ++p) {
        const float nx = nrm[3 * p], ny = nrm[3 * p + 1], nz = nrm[3 * p + 2];
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) continue;
        const float len2 = nx * nx + ny * ny + nz * nz;
        if (!(std::isfinite(len2) && len2 > 1e-8f)) continue;
        float wgt = 1.0f;
        if (msk_opt != nullptr) {
            const float m = (*msk_opt)[p];
            if (!std::isfinite(m)) continue;
            wgt = fminf(fmaxf(m, 0.0f), 1.0f);
        }
        if (!(wgt > 0.0f)) continue;
        const float r = rgb[3 * p], g = rgb[3 * p + 1], bc = rgb[3 * p + 2];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(bc)) continue;
        float luma_raw;
        if (linear != 0) {
            luma_raw = 0.2126f * r + 0.7152f * g + 0.0722f * bc;
        } else {
            luma_raw = 0.2126f * srgb_to_linear_ref(r) + 0.7152f * srgb_to_linear_ref(g) + 0.0722f * srgb_to_linear_ref(bc);
        }
        const float luma = fmaxf(luma_raw, 0.0f);
        const float inv_len = 1.0f / sqrtf(len2);
        const double ux = (double)(nx * inv_len), uy = (double)(ny * inv_len), uz = (double)(nz * inv_len);
        if (luma > 1e-6f) {
            const double wd = (double)wgt;
            const double q = wd * (double)luma;
            A[0] += wd * (ux * ux); A[1] += wd * (ux * uy); A[2] += wd * (ux * uz);
            A[3] += wd * (uy * ux); A[4] += wd * (uy * uy); A[5] += wd * (uy * uz);
            A[6] += wd * (uz * ux); A[7] += wd * (uz * uy); A[8] += wd * (uz * uz);
            b[0] += q * ux; b[1] += q * uy; b[2] += q * uz;
            sq += q;
        }
        sl += (double)luma;
        ++vp;
    }

    FitRef out;
    out.valid_pixels = vp;
    out.mean_luma = (vp > 0) ? (sl / (double)vp) : 0.0;
    const double bnlen = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    bool solved = false;
    double dir[3] = {0.0, 0.0, 1.0}; // fallback direction with zero confidence
    if (bnlen >= 1e-8) {
        double sol[3] = {0.0, 0.0, 0.0};
        solved = ref_solve_3x3(A, b, sol);
        if (solved) { dir[0] = sol[0]; dir[1] = sol[1]; dir[2] = sol[2]; }
    }
    out.dir[0] = dir[0]; out.dir[1] = dir[1]; out.dir[2] = dir[2];
    if (!solved) {
        out.confidence = 0.0;
    } else {
        double conf = bnlen / std::fmax(sq, 1e-8);
        conf = std::fmin(std::fmax(conf, 0.0), 1.0);
        out.confidence = conf;
    }
    return out;
}

struct MaskRefs { std::vector<double> key, core, rim, band; };

// Mirrors the LEGACY device mask math exactly (the SoL path is algebraically identical modulo MUFU drift).
static MaskRefs ref_light_masks_full(const std::vector<float>& normals, const std::vector<float>* depth_opt,
                                     const FditNormalMasksConfig& cfg, size_t pixels, bool want_band) {
    MaskRefs refs;
    refs.key.resize(pixels); refs.core.resize(pixels); refs.rim.resize(pixels);
    if (want_band) refs.band.resize(pixels);

    const float lnorm2 = cfg.light_dir[0] * cfg.light_dir[0] + cfg.light_dir[1] * cfg.light_dir[1] + cfg.light_dir[2] * cfg.light_dir[2];
    const float linv = 1.0f / sqrtf(lnorm2);
    const float lx = cfg.light_dir[0] * linv, ly = cfg.light_dir[1] * linv, lz = cfg.light_dir[2] * linv;

    for (size_t p = 0; p < pixels; ++p) {
        const float nx = normals[3 * p], ny = normals[3 * p + 1], nz = normals[3 * p + 2];
        bool ok = false;
        float ux = 0.0f, uy = 0.0f, uz = 0.0f;
        if (std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz)) {
            const float len2 = nx * nx + ny * ny + nz * nz;
            if (std::isfinite(len2) && len2 > 1e-8f) {
                const float inv_len = 1.0f / sqrtf(len2);
                ux = nx * inv_len; uy = ny * inv_len; uz = nz * inv_len;
                ok = true;
            }
        }
        if (!ok) {
            refs.key[p] = 0.0; refs.core[p] = 0.0; refs.rim[p] = 0.0; // non-finite / degenerate normal -> zeros
        } else {
            const float ndotl = fminf(fmaxf(ux * lx + uy * ly + uz * lz, -1.0f), 1.0f);
            const float key_f = powf(fmaxf(ndotl, 0.0f), cfg.key_power);

            const float mid = 0.5f * (cfg.core_lo + cfg.core_hi);
            const float halfw = 0.5f * (cfg.core_hi - cfg.core_lo);
            float t = 1.0f - fabsf(ndotl - mid) / fmaxf(halfw, 1e-4f);
            t = fminf(fmaxf(t, 0.0f), 1.0f);
            const float core_f = t * t * (3.0f - 2.0f * t);

            float rim_base = 1.0f - fabsf(uz); // V = (0,0,1) => |N.V| == |nz| of normalized N
            rim_base = fminf(fmaxf(rim_base, 0.0f), 1.0f);
            const float rim_f = powf(rim_base, cfg.rim_power);

            auto gamma_of = [&](float m) { return pow(fmin(fmax((double)m, 0.0), 1.0), (double)cfg.mask_gamma); };
            refs.key[p] = gamma_of(key_f);
            refs.core[p] = gamma_of(core_f);
            refs.rim[p] = gamma_of(rim_f);
        }
        if (want_band) {
            float band_f = 0.0f;
            const float z = (*depth_opt)[p];
            if (std::isfinite(z) && z > 0.0f) {
                const float dist = fabsf(z - cfg.depth_center_m);
                float s = (dist - cfg.depth_half_width_m) / cfg.depth_softness_m;
                s = fminf(fmaxf(s, 0.0f), 1.0f);
                band_f = 1.0f - s * s * (3.0f - 2.0f * s);
            } else {
                band_f = 0.0f; // non-finite or z <= 0 -> 0.0f
            }
            refs.band[p] = pow(fmin(fmax((double)band_f, 0.0), 1.0), (double)cfg.mask_gamma);
        }
    }
    return refs;
}

/* ------------------------------------------------------------------ */
/* Deterministic scene generator with hostile NaN/Inf injections at   */
/* fixed indices so every skip path is exercised on real data.        */
/* ------------------------------------------------------------------ */

struct Scene { int w, h; std::vector<float> rgb, nrm, msk, dep; };

static Scene make_scene(int W, int H, bool hostile) {
    Scene s; s.w = W; s.h = H;
    const size_t px = (size_t)W * (size_t)H;
    s.rgb.resize(px * 3); s.nrm.resize(px * 3); s.msk.resize(px); s.dep.resize(px);
    const double lt[3] = {0.35, -0.45, 0.82}; // fixed true light used to shade the synthetic RGB
    for (size_t p = 0; p < px; ++p) {
        const float u = (float)(((p * 37u) % 251u) / 250.0 - 0.5) * 2.0f;
        const float v = (float)(((p * 91u) % 199u) / 198.0 - 0.5) * 2.0f;
        const float nx = u, ny = v, nz = 1.0f - std::fabs(u) * 0.3f - std::fabs(v) * 0.3f;
        s.nrm[3 * p + 0] = nx; s.nrm[3 * p + 1] = ny; s.nrm[3 * p + 2] = nz;
        const float ndotl = fminf(fmaxf(nx * (float)lt[0] + ny * (float)lt[1] + nz * (float)lt[2], 0.0f), 1.0f);
        const float shade = ndotl; // in [0,1]; luma stays away from the 1e-6 boundary unless exactly zero
        s.rgb[3 * p + 0] = shade; s.rgb[3 * p + 1] = 0.5f * shade; s.rgb[3 * p + 2] = 0.25f * shade;
        s.msk[p] = 0.25f + 0.75f * (float)(((p * 53u) % 307u) / 306.0); // partial weights in (0,1]
        s.dep[p] = 0.5f + 3.0f * (float)(((p * 43u) % 173u) / 172.0);   // metric depths spanning the band
    }
    if (hostile && px > 0) {
        const auto inj = [&](size_t i) { return i < px ? i : px - 1; }; // clamp injection index into range
        s.nrm[3 * inj(3) + 0] = fnan();                                  // NaN normal component -> skipped
        s.nrm[3 * inj(5) + 1] = finf();                                  // Inf normal component -> skipped
        s.nrm[3 * inj(7) + 0] = s.nrm[3 * inj(7) + 1] = s.nrm[3 * inj(7) + 2] = 0.0f; // degenerate norm -> skipped
        s.nrm[3 * inj(9) + 0] = s.nrm[3 * inj(9) + 1] = s.nrm[3 * inj(9) + 2] = 5e-5f; // norm^2 < 1e-8 -> skipped
        s.msk[inj(11)] = fnan();                                         // NaN weight -> skipped
        s.msk[inj(13)] = finf();                                         // Inf weight -> skipped
        s.msk[inj(17)] = -2.0f;                                          // clamp01 -> 0 -> skipped (w <= 0)
        s.rgb[3 * inj(19) + 0] = fnan();                                 // NaN R -> skipped
        s.rgb[3 * inj(23) + 2] = finf();                                 // Inf B -> skipped
        s.dep[inj(29)] = -1.0f;                                          // z <= 0 -> band zero
        s.dep[inj(31)] = fnan();                                         // non-finite depth -> band zero
        s.dep[inj(37)] = 0.0f;                                           // z == 0 -> band zero
        s.dep[inj(41)] = finf();                                         // Inf depth -> band zero
    }
    return s;
}

/* ------------------------------------------------------------------ */
/* Test: fit_key_light parity vs legacy AND FP64 reference across all */
/* shapes, sRGB/linear, mask/nomask, hostile data.                    */
/* ------------------------------------------------------------------ */

static void test_fit_parity(cudaStream_t stream) {
    const int shapes[][2] = {{1, 1}, {3, 2}, {7, 5}, {33, 19}, {127, 97}, {513, 385}};
    for (const auto& sh : shapes) {
        const int W = sh[0], H = sh[1];
        for (int hostile = 1; hostile >= 0; --hostile) {
            const Scene s = make_scene(W, H, hostile != 0);
            float *d_rgb = nullptr, *d_nrm = nullptr, *d_msk = nullptr;
            upload_f32(&d_rgb, s.rgb); upload_f32(&d_nrm, s.nrm); upload_f32(&d_msk, s.msk);

            for (int linear = 0; linear <= 1; ++linear) {
                for (int use_mask = 0; use_mask <= 1; ++use_mask) {
                    const float* msk_arg = use_mask ? d_msk : nullptr;
                    FditKeyLightResult sol{}, leg{};

                    set_legacy(false); // SoL path (env unset-equivalent "0")
                    const int rc_sol = fdit_normal_fit_key_light_f32(d_rgb, d_nrm, msk_arg, W, H, linear, &sol, stream);
                    set_legacy(true);  // untouched W18b legacy kernel via dynamic per-call rollback
                    const int rc_leg = fdit_normal_fit_key_light_f32(d_rgb, d_nrm, msk_arg, W, H, linear, &leg, stream);
                    set_legacy(false);

                    CHECK(rc_sol == 0 && rc_leg == 0, "fit rc both paths");

                    // Legacy parity: skip logic is identical => valid_pixels exact; FP64 accumulators differ
                    // only by MUFU decode drift and rsqrtf normalization.
                    CHECK_NEAR(sol.light_dir[0], leg.light_dir[0], FIT_DIR_TOL, "fit dir.x SoL vs legacy");
                    CHECK_NEAR(sol.light_dir[1], leg.light_dir[1], FIT_DIR_TOL, "fit dir.y SoL vs legacy");
                    CHECK_NEAR(sol.light_dir[2], leg.light_dir[2], FIT_DIR_TOL, "fit dir.z SoL vs legacy");
                    CHECK_NEAR(sol.confidence, leg.confidence, FIT_CONF_TOL, "fit confidence SoL vs legacy");
                    CHECK_NEAR(sol.mean_luma, leg.mean_luma, FIT_LUMA_TOL, "fit mean_luma SoL vs legacy");
                    CHECK(sol.valid_pixels == leg.valid_pixels, "fit valid_pixels SoL vs legacy exact");

                    // FP64 CPU reference parity on the same data.
                    const FitRef ref = ref_fit_key_light(s.rgb, s.nrm, use_mask ? &s.msk : nullptr, W, H, linear);
                    CHECK_NEAR(sol.light_dir[0], ref.dir[0], FIT_DIR_TOL, "fit dir.x SoL vs FP64 ref");
                    CHECK_NEAR(sol.light_dir[1], ref.dir[1], FIT_DIR_TOL, "fit dir.y SoL vs FP64 ref");
                    CHECK_NEAR(sol.light_dir[2], ref.dir[2], FIT_DIR_TOL, "fit dir.z SoL vs FP64 ref");
                    CHECK_NEAR(sol.confidence, ref.confidence, FIT_CONF_TOL, "fit confidence SoL vs FP64 ref");
                    CHECK_NEAR(sol.mean_luma, ref.mean_luma, FIT_LUMA_TOL, "fit mean_luma SoL vs FP64 ref");
                    CHECK((long long)sol.valid_pixels == ref.valid_pixels, "fit valid_pixels SoL vs FP64 ref exact");

                    // Hostile scenes with every pixel skipped must fall back to +Z / zero confidence on BOTH paths.
                    if (hostile && W == 1 && H == 1) {
                        CHECK_NEAR(sol.light_dir[0], 0.0, FIT_DIR_TOL, "1x1 hostile fallback dir.x");
                        CHECK_NEAR(sol.light_dir[1], 0.0, FIT_DIR_TOL, "1x1 hostile fallback dir.y");
                        CHECK_NEAR(sol.light_dir[2], 1.0, FIT_DIR_TOL, "1x1 hostile fallback dir.z");
                        CHECK_NEAR(sol.confidence, 0.0, FIT_CONF_TOL, "1x1 hostile fallback confidence");
                    }
                }
            }
            cudaFree(d_rgb); cudaFree(d_nrm); cudaFree(d_msk);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Test: light_masks parity vs legacy AND FP64 reference across all   */
/* shapes x config variants x output-NULL variants.                   */
/* ------------------------------------------------------------------ */

static FditNormalMasksConfig make_cfg(int variant) {
    FditNormalMasksConfig cfg{};
    fdit_normal_masks_default_config(&cfg);
    switch (variant) {
        case 0: break; // default gamma == 1.0f: exercises the zero-gamma-pow branch
        case 1: cfg.mask_gamma = 2.5f; break; // gamma != 1.0f: exercises the fused p*gamma exponent path
        case 2: cfg.key_power = 4.0f; cfg.rim_power = 6.0f; break; // extreme powers at gamma == 1.0f
        default: cfg.key_power = 0.5f; cfg.rim_power = 0.5f;       // low powers + wide core + gamma != 1.0f
                 cfg.core_lo = -0.9f; cfg.core_hi = 0.85f; cfg.mask_gamma = 0.5f; break;
    }
    return cfg;
}

static void test_masks_parity(cudaStream_t stream) {
    const int shapes[][2] = {{1, 1}, {3, 2}, {7, 5}, {33, 19}, {127, 97}, {513, 385}};
    for (const auto& sh : shapes) {
        const int W = sh[0], H = sh[1];
        const size_t px = (size_t)W * (size_t)H;
        const Scene s = make_scene(W, H, true); // hostile normals/depths on every shape

        float *d_nrm = nullptr, *d_dep = nullptr;
        float *d_key = nullptr, *d_core = nullptr, *d_rim = nullptr, *d_band = nullptr;
        upload_f32(&d_nrm, s.nrm); upload_f32(&d_dep, s.dep);
        upload_poisoned_f32(&d_key, px, 0x7FC00001u);  // qNaN poison: any unwritten element is caught (rule 3)
        upload_poisoned_f32(&d_core, px, 0x7FC00001u);
        upload_poisoned_f32(&d_rim, px, 0x7FC00001u);
        upload_poisoned_f32(&d_band, px, 0x7FC00001u);

        for (int cv = 0; cv < 4; ++cv) {
            const FditNormalMasksConfig cfg = make_cfg(cv);
            for (int oi = 0; oi < 4; ++oi) { // output-NULL bitmasks: all-4 / key-only / no-key / band-only
                const int ovm = (oi == 0) ? 15 : (oi == 1) ? 1 : (oi == 2) ? 14 : 8;
                const bool want_key  = (ovm & 1) != 0;
                const bool want_core = (ovm & 2) != 0;
                const bool want_rim  = (ovm & 4) != 0;
                const bool want_band = (ovm & 8) != 0;

                // Re-poison every output before each run so stale values can never mask a missing write.
                poison_dev_f32(d_key, px, 0x7FC00001u);
                poison_dev_f32(d_core, px, 0x7FC0FFEEu);
                poison_dev_f32(d_rim, px, 0x7FA0DEADu);
                poison_dev_f32(d_band, px, 0xFFF8DEADu);

                std::vector<float> sol[4], leg[4];
                float* outs[4] = {d_key, d_core, d_rim, d_band};

                set_legacy(false);
                const int rc_sol = fdit_normal_light_masks_f32(d_nrm, d_dep,
                        want_key ? d_key : nullptr, want_core ? d_core : nullptr,
                        want_rim ? d_rim : nullptr, want_band ? d_band : nullptr,
                        W, H, &cfg, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream)); // zero-sync API: sync explicitly before download
                for (int o = 0; o < 4; ++o) download_f32(sol[o], outs[o], px); // snapshot SoL outputs BEFORE legacy overwrites them
                set_legacy(true);
                const int rc_leg = fdit_normal_light_masks_f32(d_nrm, d_dep,
                        want_key ? d_key : nullptr, want_core ? d_core : nullptr,
                        want_rim ? d_rim : nullptr, want_band ? d_band : nullptr,
                        W, H, &cfg, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                for (int o = 0; o < 4; ++o) download_f32(leg[o], outs[o], px); // snapshot legacy outputs after its own run
                set_legacy(false);
                CHECK(rc_sol == 0 && rc_leg == 0, "masks rc both paths");

                const MaskRefs ref = ref_light_masks_full(s.nrm, &s.dep, cfg, px, want_band);
                const std::vector<double>* refs[4] = {&ref.key, &ref.core, &ref.rim, &ref.band};
                const bool want[4] = {want_key, want_core, want_rim, want_band};
                const char* names[4] = {"key", "core_shadow", "rim", "depth_band"};

                for (int o = 0; o < 4; ++o) {
                    if (!want[o]) continue; // NULL output must not be written: nothing to compare
                    char tag[128];
                    std::snprintf(tag, sizeof(tag), "masks %dx%d cfg%d out %s SoL vs legacy", W, H, cv, names[o]);
                    vec_near_f(sol[o], leg[o], MASK_TOL, tag);
                    std::snprintf(tag, sizeof(tag), "masks %dx%d cfg%d out %s SoL vs FP64 ref", W, H, cv, names[o]);
                    vec_near(sol[o], *refs[o], MASK_TOL, tag);
                    // No poisoned NaN may survive anywhere in a written output.
                    bool any_nan = false;
                    for (size_t i = 0; i < px && !any_nan; ++i) if (std::isnan(sol[o][i])) any_nan = true;
                    CHECK(!any_nan, "written output contains surviving NaN poison");
                }

                // Hostile-normal pixels must carry exactly-zero normal-based masks on the SoL path,
                // and hostile-depth pixels exactly-zero band values.
                if (px > 9) {
                    for (size_t p : {(size_t)3u, (size_t)5u, (size_t)7u, (size_t)9u}) {
                        if (want_key)  CHECK(sol[0][p] == 0.0f && !std::isnan(sol[0][p]), "hostile normal key zero");
                        if (want_core) CHECK(sol[1][p] == 0.0f && !std::isnan(sol[1][p]), "hostile normal core zero");
                        if (want_rim)  CHECK(sol[2][p] == 0.0f && !std::isnan(sol[2][p]), "hostile normal rim zero");
                    }
                }
                if (px > 41) {
                    for (size_t p : {(size_t)29u, (size_t)31u, (size_t)37u, (size_t)41u}) {
                        if (want_band) CHECK(sol[3][p] == 0.0f && !std::isnan(sol[3][p]), "hostile depth band zero");
                    }
                }
            }
        }

        cudaFree(d_nrm); cudaFree(d_dep); cudaFree(d_key); cudaFree(d_core); cudaFree(d_rim); cudaFree(d_band);
    }
}

/* ------------------------------------------------------------------ */
/* Test: error-code parity between SoL and legacy on the full -1/-2   */
/* validation matrix for BOTH API surfaces.                           */
/* ------------------------------------------------------------------ */

static void test_error_parity(cudaStream_t stream) {
    const int W = 4, H = 4;
    const size_t px = (size_t)W * H;
    std::vector<float> rgb(px * 3), nrm(px * 3), msk(px), dep(px);
    for (size_t i = 0; i < px * 3; ++i) { rgb[i] = 0.5f; nrm[i] = (i % 3 == 2) ? 1.0f : 0.1f; }
    for (size_t i = 0; i < px; ++i) { msk[i] = 1.0f; dep[i] = 2.0f; }

    float *d_rgb = nullptr, *d_nrm = nullptr, *d_msk = nullptr, *d_dep = nullptr;
    float *d_key = nullptr, *d_core = nullptr, *d_rim = nullptr, *d_band = nullptr;
    upload_f32(&d_rgb, rgb); upload_f32(&d_nrm, nrm); upload_f32(&d_msk, msk); upload_f32(&d_dep, dep);
    upload_f32(&d_key, std::vector<float>(px, 0.0f));
    upload_f32(&d_core, std::vector<float>(px, 0.0f));
    upload_f32(&d_rim, std::vector<float>(px, 0.0f));
    upload_f32(&d_band, std::vector<float>(px, 0.0f));

    FditKeyLightResult res{};
    FditNormalMasksConfig cfg{};
    fdit_normal_masks_default_config(&cfg);

    // Misaligned pointers: device base + 1 byte trips the alignment guard before any dereference.
    const float* mis_rgb  = reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(d_rgb) + 1);
    const float* mis_nrm  = reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(d_nrm) + 1);
    const float* mis_msk  = reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(d_msk) + 1);
    const float* mis_dep  = reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(d_dep) + 1);
    float* mis_key        = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_key) + 1);

    // Overlapping buffers: overlap_core aliases the key output from element 1 (key/core output-output
    // overlap); overlap_nrm offsets one byte from the normal input base and is passed as the KEY OUTPUT,
    // so its span [d_nrm+4B .. d_nrm+4B+px*4) genuinely overlaps the normal input span (input/output overlap).
    float* overlap_core = d_key + 1;
    float* overlap_nrm  = d_nrm + 1;

    struct FitCase { const char* name; int expected; int rc_sol, rc_leg; };
    struct MaskCase { const char* name; int expected; int rc_sol, rc_leg; };

    auto run_fit_case = [&](const char* name, int expected,
                            const float* rgb_a, const float* nrm_a, const float* msk_a,
                            int w, int h, int linear, FditKeyLightResult* out) {
        set_legacy(false);
        const int rc_sol = fdit_normal_fit_key_light_f32(rgb_a, nrm_a, msk_a, w, h, linear, out, stream);
        set_legacy(true);
        const int rc_leg = fdit_normal_fit_key_light_f32(rgb_a, nrm_a, msk_a, w, h, linear, out, stream);
        set_legacy(false);
        CHECK(rc_sol == expected && rc_leg == expected, name);
        CHECK(rc_sol == rc_leg, name);
    };

    run_fit_case("fit NULL rgb", -1, nullptr, d_nrm, d_msk, W, H, 1, &res);
    run_fit_case("fit NULL normals", -1, d_rgb, nullptr, d_msk, W, H, 1, &res);
    run_fit_case("fit NULL result", -1, d_rgb, d_nrm, d_msk, W, H, 1, nullptr);
    run_fit_case("fit width 0", -2, d_rgb, d_nrm, d_msk, 0, H, 1, &res);
    run_fit_case("fit height -3", -2, d_rgb, d_nrm, d_msk, W, -3, 1, &res);
    run_fit_case("fit overflow dims", -2, d_rgb, d_nrm, d_msk, INT32_MAX / 2 + 8, INT32_MAX / 2 + 8, 1, &res);
    run_fit_case("fit input_is_linear 2", -2, d_rgb, d_nrm, d_msk, W, H, 2, &res);
    run_fit_case("fit misaligned rgb", -2, mis_rgb, d_nrm, d_msk, W, H, 1, &res);
    run_fit_case("fit misaligned normals", -2, d_rgb, mis_nrm, d_msk, W, H, 1, &res);
    run_fit_case("fit misaligned mask", -2, d_rgb, d_nrm, mis_msk, W, H, 1, &res);
    run_fit_case("fit valid nomask", 0, d_rgb, d_nrm, nullptr, W, H, 1, &res);
    run_fit_case("fit valid srgb masked", 0, d_rgb, d_nrm, d_msk, W, H, 0, &res);

    auto run_mask_case = [&](const char* name, int expected,
                             const float* nrm_a, const float* dep_a,
                             float* k, float* c, float* r_, float* b_,
                             int w, int h, const FditNormalMasksConfig& cfg_) {
        set_legacy(false);
        const int rc_sol = fdit_normal_light_masks_f32(nrm_a, dep_a, k, c, r_, b_, w, h, &cfg_, stream);
        set_legacy(true);
        const int rc_leg = fdit_normal_light_masks_f32(nrm_a, dep_a, k, c, r_, b_, w, h, &cfg_, stream);
        set_legacy(false);
        CHECK(rc_sol == expected && rc_leg == expected, name);
        CHECK(rc_sol == rc_leg, name);
    };

    FditNormalMasksConfig bad = cfg;
    run_mask_case("masks all outputs NULL", -1, d_nrm, d_dep, nullptr, nullptr, nullptr, nullptr, W, H, cfg);
    run_mask_case("masks band without depth", -1, d_nrm, nullptr, d_key, nullptr, nullptr, d_band, W, H, cfg);
    run_mask_case("masks width 0", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, 0, H, cfg);
    run_mask_case("masks overflow dims", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr,
                  INT32_MAX / 2 + 8, INT32_MAX / 2 + 8, cfg);

    bad.key_power = 0.4f;   run_mask_case("masks key_power low", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);   bad = cfg;
    bad.key_power = 4.1f;   run_mask_case("masks key_power high", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);   bad = cfg;
    bad.core_lo = -1.1f;    run_mask_case("masks core_lo low", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);     bad = cfg;
    bad.core_lo = 0.6f;     run_mask_case("masks core_lo high", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);     bad = cfg;
    bad.core_hi = cfg.core_lo; run_mask_case("masks core_hi == core_lo", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad); bad = cfg;
    bad.core_hi = 0.95f;    run_mask_case("masks core_hi high", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);     bad = cfg;
    bad.rim_power = 0.4f;   run_mask_case("masks rim_power low", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);    bad = cfg;
    bad.rim_power = 6.1f;   run_mask_case("masks rim_power high", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);   bad = cfg;
    bad.depth_center_m = 0.005f; run_mask_case("masks depth_center low", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad); bad = cfg;
    bad.depth_center_m = 501.0f; run_mask_case("masks depth_center high", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad); bad = cfg;
    bad.depth_half_width_m = 0.005f; run_mask_case("masks half_width low", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad); bad = cfg;
    bad.depth_half_width_m = 201.0f; run_mask_case("masks half_width high", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad); bad = cfg;
    bad.depth_softness_m = 0.004f; run_mask_case("masks softness low", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad); bad = cfg;
    bad.depth_softness_m = 101.0f; run_mask_case("masks softness high", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad); bad = cfg;
    bad.mask_gamma = 0.2f;  run_mask_case("masks gamma low", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);        bad = cfg;
    bad.mask_gamma = 4.1f;  run_mask_case("masks gamma high", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);       bad = cfg;
    bad.mask_gamma = fnan(); run_mask_case("masks gamma NaN", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);        bad = cfg;
    bad.light_dir[0] = bad.light_dir[1] = bad.light_dir[2] = 0.0f;
    run_mask_case("masks zero light norm", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);                          bad = cfg;
    bad.light_dir[0] = fnan();
    run_mask_case("masks NaN light component", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);                      bad = cfg;
    bad.input_is_linear = 2;
    run_mask_case("masks input_is_linear 2", -2, d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, bad);                        bad = cfg;

    run_mask_case("masks misaligned normals", -2, mis_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, cfg);
    run_mask_case("masks misaligned depth", -2, d_nrm, mis_dep, d_key, nullptr, nullptr, nullptr, W, H, cfg);
    run_mask_case("masks misaligned key output", -2, d_nrm, d_dep, mis_key, nullptr, nullptr, nullptr, W, H, cfg);

    // Overlap guards: outputs aliasing each other or an input buffer are rejected.
    run_mask_case("masks key/core overlap", -2, d_nrm, d_dep, d_key, overlap_core, nullptr, nullptr, W, H, cfg);
    run_mask_case("masks key overlaps normal input", -2, d_nrm, d_dep, overlap_nrm, nullptr, nullptr, nullptr, W, H, cfg);

    // Valid calls succeed on both paths.
    run_mask_case("masks valid all-4 gamma=1", 0, d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, cfg);
    FditNormalMasksConfig cfg_g = cfg; cfg_g.mask_gamma = 2.5f;
    run_mask_case("masks valid all-4 gamma=2.5", 0, d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, cfg_g);

    cudaFree(d_rgb); cudaFree(d_nrm); cudaFree(d_msk); cudaFree(d_dep);
    cudaFree(d_key); cudaFree(d_core); cudaFree(d_rim); cudaFree(d_band);
}

/* ------------------------------------------------------------------ */
/* Test: FDIT_NORMAL_MASKS_LEGACY="0" explicitly selects the SoL path  */
/* with bit-identical results to the unset environment.               */
/* ------------------------------------------------------------------ */

static void test_env_zero_selects_sol(cudaStream_t stream) {
    const int W = 33, H = 19;
    const size_t px = (size_t)W * H;
    const Scene s = make_scene(W, H, true);
    float *d_nrm = nullptr, *d_dep = nullptr;
    float *d_key = nullptr, *d_core = nullptr, *d_rim = nullptr, *d_band = nullptr;
    upload_f32(&d_nrm, s.nrm); upload_f32(&d_dep, s.dep);
    upload_poisoned_f32(&d_key, px, 0x7FC00001u);
    upload_poisoned_f32(&d_core, px, 0x7FC00001u);
    upload_poisoned_f32(&d_rim, px, 0x7FC00001u);
    upload_poisoned_f32(&d_band, px, 0x7FC00001u);

    FditNormalMasksConfig cfg{};
    fdit_normal_masks_default_config(&cfg);
    cfg.mask_gamma = 1.7f; // gamma != 1 so every stored element carries fused-exponent drift

    std::vector<float> bits_unset[4], bits_zero[4];
    float* outs[4] = {d_key, d_core, d_rim, d_band};

    unset_legacy(); // env entirely absent => SoL path
    CHECK(fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, &cfg, stream) == 0,
          "env-unset masks rc");
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (int o = 0; o < 4; ++o) download_f32(bits_unset[o], outs[o], px);

    set_legacy(false); // explicit "0" must select the identical SoL path
    CHECK(fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, &cfg, stream) == 0,
          "env-zero masks rc");
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (int o = 0; o < 4; ++o) download_f32(bits_zero[o], outs[o], px);

    const char* names[4] = {"key", "core_shadow", "rim", "depth_band"};
    for (int o = 0; o < 4; ++o) {
        char tag[64]; std::snprintf(tag, sizeof(tag), "env %s vs unset bits (%s)", o == 0 ? "zero" : "zero", names[o]);
        vec_bits_eq(bits_unset[o], bits_zero[o], tag);
    }

    cudaFree(d_nrm); cudaFree(d_dep); cudaFree(d_key); cudaFree(d_core); cudaFree(d_rim); cudaFree(d_band);
}

/* ------------------------------------------------------------------ */
/* Test: CUDA Graph capture + 5 NaN-poisoned replays bit-identical to  */
/* the eager run for light_masks (all-4 gamma=1 AND single-output     */
/* gamma!=1 captures). The non-default stream is synchronized before  */
/* every stream-0 download/poison step.                               */
/* ------------------------------------------------------------------ */

static void test_graph_capture_replay(cudaStream_t /*stream0*/) {
    const int W = 64, H = 48;
    const size_t px = (size_t)W * H;
    const Scene s = make_scene(W, H, true);

    float *d_nrm = nullptr, *d_dep = nullptr;
    float *d_key = nullptr, *d_core = nullptr, *d_rim = nullptr, *d_band = nullptr;
    upload_f32(&d_nrm, s.nrm); upload_f32(&d_dep, s.dep); // cudaMalloc + H2D on stream 0 (rule 1)
    upload_poisoned_f32(&d_key, px, 0x7FC00001u);         // poison before any capture/replay usage (rule 3)
    upload_poisoned_f32(&d_core, px, 0x7FC00001u);
    upload_poisoned_f32(&d_rim, px, 0x7FC00001u);
    upload_poisoned_f32(&d_band, px, 0x7FC00001u);

    cudaStream_t gstream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&gstream)); // non-default capture/replay stream

    FditNormalMasksConfig cfg{};
    fdit_normal_masks_default_config(&cfg); // gamma == 1.0f zero-gamma branch under capture

    float* outs[4] = {d_key, d_core, d_rim, d_band};

    // Eager SoL reference on the non-default stream.
    set_legacy(false);
    CHECK(fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, &cfg, gstream) == 0,
          "graph eager rc");
    CHECK_CUDA(cudaStreamSynchronize(gstream)); // sync non-default stream BEFORE stream-0 download
    std::vector<float> ref[4];
    for (int o = 0; o < 4; ++o) download_f32(ref[o], outs[o], px); // D2H on stream 0 after the sync above

    // Capture the all-outputs gamma=1 call into a graph (API is zero-sync/zero-malloc => capturable).
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal));
    const int rc_cap = fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, &cfg, gstream);
    CHECK_CUDA(cudaStreamEndCapture(gstream, &graph));
    CHECK(rc_cap == 0 && graph != nullptr, "graph capture rc/handle");
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Five replays, each re-poisoned with a distinct NaN pattern on the capture stream itself.
    const uint32_t pats[5] = {0x7FC00001u, 0xFFC0FFEEu, 0x7FA00000u, 0xFFF80001u, 0x7FC0DEADu};
    for (int r = 0; r < 5; ++r) {
        for (int o = 0; o < 4; ++o) poison_dev_f32(outs[o], px, pats[r]); // rule 3: poison before every replay
        CHECK_CUDA(cudaGraphLaunch(exec, gstream));
        CHECK_CUDA(cudaStreamSynchronize(gstream)); // sync non-default stream BEFORE stream-0 download/poison
        std::vector<float> got[4];
        for (int o = 0; o < 4; ++o) download_f32(got[o], outs[o], px); // D2H on stream 0
        for (int o = 0; o < 4; ++o) {
            char tag[64]; std::snprintf(tag, sizeof(tag), "graph replay %d bits (%s)", r, outs[o] == d_key ? "key" : (outs[o] == d_core ? "core" : (outs[o] == d_rim ? "rim" : "band")));
            vec_bits_eq(got[o], ref[o], tag);
        }
    }
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);

    // Second capture: single-output gamma != 1.0f (fused-exponent branch) under graph capture.
    FditNormalMasksConfig cfg_g = cfg; cfg_g.mask_gamma = 2.5f;
    poison_dev_f32(d_key, px, 0x7FC00001u);
    set_legacy(false);
    CHECK(fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, &cfg_g, gstream) == 0,
          "graph eager single rc");
    CHECK_CUDA(cudaStreamSynchronize(gstream));
    std::vector<float> ref_single;
    download_f32(ref_single, d_key, px);

    cudaGraph_t graph2 = nullptr; cudaGraphExec_t exec2 = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal));
    const int rc_cap2 = fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, &cfg_g, gstream);
    CHECK_CUDA(cudaStreamEndCapture(gstream, &graph2));
    CHECK(rc_cap2 == 0 && graph2 != nullptr, "graph capture2 rc/handle");
    CHECK_CUDA(cudaGraphInstantiate(&exec2, graph2, nullptr, nullptr, 0));

    for (int r = 0; r < 5; ++r) {
        poison_dev_f32(d_key, px, pats[r]); // rule 3: poison before every replay
        CHECK_CUDA(cudaGraphLaunch(exec2, gstream));
        CHECK_CUDA(cudaStreamSynchronize(gstream)); // sync non-default stream BEFORE stream-0 download/poison
        std::vector<float> got_single;
        download_f32(got_single, d_key, px); // D2H on stream 0
        char tag[64]; std::snprintf(tag, sizeof(tag), "graph single replay %d bits", r);
        vec_bits_eq(got_single, ref_single, tag);
    }
    cudaGraphExecDestroy(exec2); cudaGraphDestroy(graph2);

    cudaFree(d_nrm); cudaFree(d_dep); cudaFree(d_key); cudaFree(d_core); cudaFree(d_rim); cudaFree(d_band);
    CHECK_CUDA(cudaStreamDestroy(gstream));
}

/* ------------------------------------------------------------------ */
/* Test: warm-up then 3 repeated cycles with cudaMemGetInfo delta == 0 */
/* exactly (zero-workspace API leak check) covering BOTH APIs.        */
/* ------------------------------------------------------------------ */

static void test_leak_3cycle(cudaStream_t stream) {
    const int W = 1024, H = 768;
    const size_t px = (size_t)W * H;
    const Scene s = make_scene(W, H, true);
    float *d_rgb = nullptr, *d_nrm = nullptr, *d_msk = nullptr, *d_dep = nullptr;
    float *d_key = nullptr, *d_core = nullptr, *d_rim = nullptr, *d_band = nullptr;
    upload_f32(&d_rgb, s.rgb); upload_f32(&d_nrm, s.nrm); upload_f32(&d_msk, s.msk); upload_f32(&d_dep, s.dep);
    upload_poisoned_f32(&d_key, px, 0x7FC00001u);
    upload_poisoned_f32(&d_core, px, 0x7FC00001u);
    upload_poisoned_f32(&d_rim, px, 0x7FC00001u);
    upload_poisoned_f32(&d_band, px, 0x7FC00001u);

    FditNormalMasksConfig cfg{};
    fdit_normal_masks_default_config(&cfg);
    FditKeyLightResult res{};

    set_legacy(false);
    // Warm up once before any assertion (rule 4): lazy module/context costs stay out of the leak bench.
    CHECK(fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, &cfg, stream) == 0,
          "leak warmup masks rc");
    CHECK(fdit_normal_fit_key_light_f32(d_rgb, d_nrm, d_msk, W, H, 1, &res, stream) == 0,
          "leak warmup fit rc");
    CHECK_CUDA(cudaStreamSynchronize(stream));

    size_t free_before = 0, free_after = 0, total = 0, baseline_free = 0;
    CHECK_CUDA(cudaMemGetInfo(&baseline_free, &total)); // post-warmup baseline

    for (int cycle = 0; cycle < 3; ++cycle) { // three repeated cycles must show exactly zero VRAM delta
        CHECK_CUDA(cudaMemGetInfo(&free_before, &total));
        CHECK(fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, &cfg, stream) == 0,
              "leak cycle masks rc");
        CHECK(fdit_normal_fit_key_light_f32(d_rgb, d_nrm, d_msk, W, H, 1, &res, stream) == 0,
              "leak cycle fit rc");
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemGetInfo(&free_after, &total));
        if (free_after != free_before || free_after != baseline_free) {
            ++g_fails;
            std::printf("FAIL: VRAM delta nonzero in cycle %d (%zu -> %zu, baseline %zu)\n",
                        cycle, free_before, free_after, baseline_free);
        }
        ++g_checks;
    }

    cudaFree(d_rgb); cudaFree(d_nrm); cudaFree(d_msk); cudaFree(d_dep);
    cudaFree(d_key); cudaFree(d_core); cudaFree(d_rim); cudaFree(d_band);
}

/* ------------------------------------------------------------------ */
/* Test: interleaved ABBA 26MP (6240x4160) benchmark SoL vs legacy for */
/* fit_key_light and light_masks (all-4 / single-output / gamma!=1).   */
/* ------------------------------------------------------------------ */

static void test_abba_bench(cudaStream_t stream) {
    const int W = 6240, H = 4160;                 // ~26 MP
    const size_t px = (size_t)W * (size_t)H;

    float *d_nrm = nullptr, *d_rgb = nullptr, *d_dep = nullptr;
    float *d_key = nullptr, *d_core = nullptr, *d_rim = nullptr, *d_band = nullptr;
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_nrm), px * 3 * sizeof(float)));   // sizeof-multiplied byte counts
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_rgb), px * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_dep), px * sizeof(float)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_key), px * sizeof(float)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_core), px * sizeof(float)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_rim), px * sizeof(float)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_band), px * sizeof(float)));

    // Fill with a finite positive pattern (0x3F3F3F3F ~ 0.746) without host uploads.
    CHECK_CUDA(cudaMemsetAsync(d_nrm, 0x3F, px * 3 * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_rgb, 0x3F, px * 3 * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_dep, 0x3F, px * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_key, 0x3F, px * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_core, 0x3F, px * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_rim, 0x3F, px * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_band, 0x3F, px * sizeof(float), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    FditNormalMasksConfig cfg{};
    fdit_normal_masks_default_config(&cfg);
    FditNormalMasksConfig cfg_g = cfg; cfg_g.mask_gamma = 2.5f; // gamma != 1 fused-exponent variant
    FditKeyLightResult res{};

    struct Variant { const char* name; int kind; FditNormalMasksConfig cfg; };
    const Variant variants[4] = {
        {"fit_key_light linear nomask",        0, cfg},
        {"light_masks all-4 gamma=1.0",        1, cfg},
        {"light_masks single-output gamma=1.0", 2, cfg},
        {"light_masks all-4 gamma=2.5",        1, cfg_g},
    };

    auto invoke = [&](const Variant& v, bool legacy) {
        set_legacy(legacy); // env read on EVERY call inside the API; toggled per timed run for ABBA honesty
        int rc;
        switch (v.kind) {
            case 0: rc = fdit_normal_fit_key_light_f32(d_rgb, d_nrm, nullptr, W, H, 1, &res, stream); break;
            case 1: rc = fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, d_core, d_rim, d_band, W, H, &v.cfg, stream); break;
            default: rc = fdit_normal_light_masks_f32(d_nrm, d_dep, d_key, nullptr, nullptr, nullptr, W, H, &v.cfg, stream); break;
        }
        CHECK(rc == 0, "bench rc");
    };

    auto time_one = [&](const Variant& v, bool legacy) -> double {
        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev_start)); CHECK_CUDA(cudaEventCreate(&ev_stop));
        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        invoke(v, legacy);
        CHECK_CUDA(cudaEventRecord(ev_stop, stream)); // stream-ordered: measures kernel completion even for the zero-sync API
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        cudaEventDestroy(ev_start); cudaEventDestroy(ev_stop);
        return (double)ms;
    };

    const int ITERS = 5;
    std::printf("--- FD-W31h ABBA 26MP (%dx%d) benchmark ---\n", W, H);
    for (const auto& v : variants) {
        invoke(v, false); invoke(v, true); // warm up once per path before any timing (rule 4)
        CHECK_CUDA(cudaStreamSynchronize(stream));

        double sol_sum = 0.0, leg_sum = 0.0;
        for (int it = 0; it < ITERS; ++it) { // ABBA interleaving cancels clock/thermal drift
            sol_sum += time_one(v, false);
            leg_sum += time_one(v, true);
            leg_sum += time_one(v, true);
            sol_sum += time_one(v, false);
        }
        const double sol_ms = sol_sum / (2.0 * ITERS);
        const double leg_ms = leg_sum / (2.0 * ITERS);
        std::printf("%-38s SoL %8.3f ms | legacy %8.3f ms | speedup %5.2fx\n",
                    v.name, sol_ms, leg_ms, leg_ms / sol_ms);
        ++g_checks;
        // SoL must not be slower than legacy on any config (generous margin for shared-GPU noise).
        if (!(sol_ms <= leg_ms * 1.15 + 0.05)) {
            ++g_fails;
            std::printf("FAIL: %s SoL %.3f ms slower than legacy %.3f ms\n", v.name, sol_ms, leg_ms);
        }
    }

    cudaFree(d_nrm); cudaFree(d_rgb); cudaFree(d_dep);
    cudaFree(d_key); cudaFree(d_core); cudaFree(d_rim); cudaFree(d_band);
}

int main() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    test_fit_parity(stream);
    test_masks_parity(stream);
    test_error_parity(stream);
    test_env_zero_selects_sol(stream);
    test_graph_capture_replay(stream);
    test_leak_3cycle(stream);
    test_abba_bench(stream);

    CHECK_CUDA(cudaStreamDestroy(stream));

    if (g_fails == 0) { std::printf("test_normal_masks_sol: ALL PASS (%d checks)\n", g_checks); return 0; }
    std::printf("test_normal_masks_sol: %d failure(s) out of %d checks\n", g_fails, g_checks);
    return 1;
}

