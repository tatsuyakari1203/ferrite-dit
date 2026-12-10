/*
 * Ferrite-DiT Wave FD-W31i -- Speed-of-Light halo renderer test suite (standalone executable,
 * NO test framework deps). Covers:
 *   a) Parity vs the untouched legacy path (FDIT_HALO_3D_LEGACY=1, tol <= 1e-4) AND vs an
 *      independent FP64 CPU reference (tol <= 1e-3) across all 8 template combos (sRGB/linear x
 *      depth/no-depth x occ/no-occ), OOP and in-place, tilted & extreme-aspect ellipses (forcing
 *      the anchor-repair fallback), edge-clipped ROIs, intensity==0 & empty ROI (exact 0-ULP
 *      outside-ROI & identity bits).
 *   b) Hostile NaN/Inf/extreme inputs inside ROI: all-finite outputs, exact outside-ROI 0-ULP raw
 *      bits preserved including NaN payloads (in-place and out-of-place).
 *   c) Dynamic FDIT_HALO_3D_LEGACY toggle ("1" vs "0" vs unset) + full error-code parity (-1/-2).
 *   d) CUDA Graph capture + poisoned replay x5 (OOP and in-place, SoL and legacy) + 0 B VRAM leak
 *      check x3 (SoL and legacy), one warm-up cycle before any cudaMemGetInfo delta assertion.
 *   e) 26 MP (6240x4160) honest ABBA benchmark: full-frame portrait halo ROI + large ROI + OOP
 *      copy-dominant + in-place render-dominant, printing ms and speedup.
 *
 * Test hygiene: all device memory goes through cudaMalloc + cudaMemcpyHostToDevice (host vector
 * .data() is never passed to a kernel); every cudaMemcpy byte count is multiplied by sizeof(T);
 * device output buffers are poisoned before CUDA Graph capture & replay; one warm-up cycle runs
 * before any cudaMemGetInfo delta assertion; NaN checks use std::isnan plus uint32_t bit inspection.
 */

#include "fdit_halo_3d.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = (a), _b = (b); \
    const double _e = fabs(_a - _b); \
    if (_e <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s max_err=%.3e tol=%.3e (line %d)\n", \
                                 (msg), _e, (double)(tol), __LINE__); } \
} while (0)

static const double TEST_PI = 3.14159265358979323846;

/* ------------------------------------------------------------------ */
/* Small helpers (house style).                                        */
/* ------------------------------------------------------------------ */

static bool f32_is_nan_bits(float x) {           /* NaN via uint32_t bit pattern */
    uint32_t u; std::memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

static bool scan_all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i]) || std::isnan(v[i]) || f32_is_nan_bits(v[i])) return false;
    }
    return true;
}

static bool buf_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;   /* 0-ULP incl. NaN payloads */
}

static double buf_max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = fmax(m, fabs((double)a[i] - (double)b[i]));
    return m;
}

static float* dev_alloc_bytes(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess || !p) return nullptr;
    return reinterpret_cast<float*>(p);
}

static void upload_f32(float* dst, const std::vector<float>& src) {          /* rule: x sizeof(T) */
    cudaMemcpy(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);
}

static void download_f32(std::vector<float>& dst, const float* src, size_t n_elems) {
    dst.resize(n_elems);
    cudaMemcpy(dst.data(), src, n_elems * sizeof(float), cudaMemcpyDeviceToHost);   /* rule: x sizeof(T) */
}

/* Deterministic pseudo-random in [0,1). */
static float det_rand(int x, int y, int seed) {
    uint32_t h = static_cast<uint32_t>(x) * 73856093u ^
                 static_cast<uint32_t>(y) * 19349663u ^
                 static_cast<uint32_t>(seed) * 362437u;
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

/* Sprinkle raw 32-bit patterns (NaN/Inf payloads included) into sparse float slots of any buffer. */
static void inject_patterns(std::vector<float>& v, uint32_t pat_base) {
    const uint32_t pats[4] = { pat_base, pat_base ^ 0x80000000u, 0x7FC0DEADu, 0x7FA1D00Du };
    for (size_t i = 0; i < v.size(); i += 997) {          /* every ~997th float slot */
        const uint32_t p = pats[(i / 997) & 3u];
        std::memcpy(&v[i], &p, sizeof(p));
    }
}

/* Dynamic per-call rollback toggle: exactly "1" selects the legacy path; anything else (incl.
 * unset and "0") selects the SoL path. The library re-reads getenv on EVERY call. */
static void set_legacy_env(const char* v) {
    if (!v) ::unsetenv("FDIT_HALO_3D_LEGACY");
    else    ::setenv("FDIT_HALO_3D_LEGACY", v, 1);
}

size_t gpu_used_bytes() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* Host mirror of the library's tight-ROI rectangle computation. */
static void roi_rect(const FditHalo3DConfig& c, int W, int H, int& x0, int& x1, int& y0, int& y1) {
    const double outer_sigma_d = (double)(c.outer_sigma_mult * c.core_sigma);
    double half_d = (double)fmaxf(c.rx, c.ry) + 4.0 * outer_sigma_d;
    half_d = fmin(fmax(half_d, 0.0), 1e15);
    const double cxd = fmin(fmax((double)c.cx, -1e15), 1e15);
    const double cyd = fmin(fmax((double)c.cy, -1e15), 1e15);
    int64_t a = (int64_t)floor(cxd - half_d); if (a < 0) a = 0; if (a > W) a = W;
    int64_t b = (int64_t)ceil(cxd + half_d) + 1; if (b < a) b = a; if (b > W) b = W;
    int64_t d = (int64_t)floor(cyd - half_d); if (d < 0) d = 0; if (d > H) d = H;
    int64_t e = (int64_t)ceil(cyd + half_d) + 1; if (e < d) e = d; if (e > H) e = H;
    x0 = (int)a; x1 = (int)b; y0 = (int)d; y1 = (int)e;
}

/* ================================================================== */
/* Independent FP64 CPU reference (dense-sampling nearest curve point). */
/* ================================================================== */

static const int REF_N = 512;
static double g_tab_cos[REF_N + 1];
static double g_tab_sin[REF_N + 1];

static void ref_build_table() {
    const double step = (TEST_PI * 0.5) / REF_N;
    for (int i = 0; i <= REF_N; ++i) {
        const double t = i * step;
        g_tab_cos[i] = std::cos(t);
        g_tab_sin[i] = std::sin(t);
    }
}

/* Brute-force nearest-curve-parameter search in folded Q1 space: dense grid scan + narrowing
 * refinement rounds. Completely independent of the GPU Halley/anchor/fallback code path. */
static void ref_theta_q1(double pa, double pb, double rx, double ry, double& thq, double& d2) {
    auto gval = [&](double t) {
        const double c = std::cos(t), s = std::sin(t);
        const double dx = rx * c - pa, dy = ry * s - pb;
        return dx * dx + dy * dy;
    };

    if (pa == 0.0 && pb == 0.0) {                    /* exact (0,0) guard: minor-axis end */
        thq = (rx >= ry) ? (TEST_PI * 0.5) : 0.0;
        d2 = gval(thq);
        return;
    }

    const double step = (TEST_PI * 0.5) / REF_N;
    double bestv = gval(0.0); int bi = 0;
    for (int i = 1; i <= REF_N; ++i) {
        const double dx = rx * g_tab_cos[i] - pa, dy = ry * g_tab_sin[i] - pb;
        const double v = dx * dx + dy * dy;
        if (v < bestv) { bestv = v; bi = i; }
    }

    double lo = (bi > 0 ? bi - 1 : 0) * step;
    double hi = (bi < REF_N ? bi + 1 : REF_N) * step;

    double bt_best = bi * step, bv_best = bestv;
    for (int round = 0; round < 3; ++round) {
        const int M = 32;
        double lt = lo, lv = gval(lo);
        for (int k = 1; k <= M; ++k) {
            const double t = lo + (hi - lo) * (double(k) / double(M));
            const double v = gval(t);
            if (v < lv) { lv = v; lt = t; }
        }
        if (lv < bv_best) { bv_best = lv; bt_best = lt; }
        const double hs = (hi - lo) / double(M);
        lo = lt - hs; if (lo < 0.0) lo = 0.0;
        hi = lt + hs; if (hi > TEST_PI * 0.5) hi = TEST_PI * 0.5;
    }

    thq = bt_best;
    d2 = gval(thq);
}

/* Per-config reference context: every derived constant mirrors the library host-side computation. */
struct RefCtx {
    const FditHalo3DConfig* c;
    double ct, st_;                                  /* cos/sin of tilt in radians */
    float k_eff, wrap_cap, soft;                     /* derived scalars (float mirrors) */
    float r_in_b, r_out_b;                           /* bounce taper band */
    float core_sigma, inner_sigma, outer_sigma;      /* layer sigmas before thickness modulation */
    const float* h_src;                              /* host source RGB triplets */
    const float* h_depth;                            /* host depth map or nullptr */
    const float* h_occ;                              /* host occluder map or nullptr */
    int W;
};

static double ref_fin_f(float v) { return std::isfinite(v) ? (double)v : 0.0; }   /* sanitize mirror */
static double ref_clamp01_d(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }
static double ref_sig_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

static double ref_srgb_to_linear_d(double cv) {
    cv = fmax(cv, 0.0);
    if (cv <= (double)0.04045f) return cv / (double)12.92f;
    return std::pow((cv + (double)0.055f) / (double)1.055f, (double)2.4f);
}
static double ref_linear_to_srgb_d(double lv) {
    lv = fmax(lv, 0.0);
    const double s = (lv <= (double)0.0031308f) ? ((double)12.92f * lv)
                                                : ((double)1.055f * std::pow(lv, (double)(1.0f / 2.4f)) - (double)0.055f);
    return ref_clamp01_d(s);
}

static void ref_make_ctx(RefCtx& R, const FditHalo3DConfig* c,
                         const float* h_src, const float* h_depth, const float* h_occ, int W) {
    R.c = c; R.h_src = h_src; R.h_depth = h_depth; R.h_occ = h_occ; R.W = W;
    const double tilt_rad = (double)c->tilt_deg * (TEST_PI / 180.0);
    R.ct = std::cos(tilt_rad);
    R.st_ = std::sin(tilt_rad);
    R.k_eff = fminf(fmaxf(c->hdr_knee, 1e-3f), 0.9f);
    R.wrap_cap = fminf(c->light_wrap, 0.08f);
    R.core_sigma = c->core_sigma;
    R.inner_sigma = c->inner_sigma_mult * c->core_sigma;      /* float multiply mirror */
    R.outer_sigma = c->outer_sigma_mult * c->core_sigma;      /* float multiply mirror */
    R.r_in_b  = fminf(R.inner_sigma, R.outer_sigma);
    R.r_out_b = fmaxf(R.inner_sigma, R.outer_sigma);
    R.soft = fmaxf(0.5f * c->depth_margin, 1e-4f);
}

/* Full per-pixel reference render mirroring the documented contract in FP64. */
static void ref_render_pixel(const RefCtx& R, int gx, int gy, double& oR, double& oG, double& oB) {
    const FditHalo3DConfig* c = R.c;
    const int64_t di = (int64_t)gy * R.W + gx;
    const int64_t base = di * 3;

    double bR = ref_fin_f(R.h_src[base + 0]);
    double bG = ref_fin_f(R.h_src[base + 1]);
    double bB = ref_fin_f(R.h_src[base + 2]);
    if (!c->input_is_linear) {
        bR = ref_srgb_to_linear_d(bR); bG = ref_srgb_to_linear_d(bG); bB = ref_srgb_to_linear_d(bB);
    }

    const float dxf = (float)gx - c->cx;
    const float dyf = (float)gy - c->cy;
    const double ad = (double)dxf * R.ct + (double)dyf * R.st_;     /* rotate by -tilt */
    const double bd = -(double)dxf * R.st_ + (double)dyf * R.ct;
    const double pa = fabs((double)fabsf((float)ad));               /* device folds via float fabsf */
    const double pb = fabs((double)fabsf((float)bd));

    double thq, d2;
    ref_theta_q1(pa, pb, c->rx, c->ry, thq, d2);

    double th;
    if (ad >= 0.0 && bd >= 0.0)      th = thq;
    else if (ad < 0.0 && bd >= 0.0)  th = TEST_PI - thq;
    else if (ad < 0.0 && bd < 0.0)   th = TEST_PI + thq;
    else                             th = 2.0 * TEST_PI - thq;

    const double stv = std::sin(th);
    const double m = (double)c->thickness_back_ratio +
                     ((double)c->thickness_front_ratio - (double)c->thickness_back_ratio) * ref_sig_d(-2.0 * stv);

    double vis_d = 1.0;
    if (c->has_head_depth && R.h_depth) {
        const float draw = R.h_depth[di];
        const bool dfok = std::isfinite(draw);
        const double dm = dfok ? (double)draw : 0.0;
        const double z_halo = (double)c->head_depth + (double)c->halo_depth_tilt * stv;
        vis_d = dfok ? ref_sig_d((dm - (z_halo - (double)c->depth_margin)) / (double)R.soft) : 1.0;
    }
    double vis_o = 1.0;
    if (R.h_occ) vis_o = 1.0 - ref_clamp01_d(ref_fin_f(R.h_occ[di]));
    const double vis = fmin(vis_d, vis_o);
    const double veil = ref_clamp01_d(vis + (double)R.wrap_cap * (1.0 - vis));

    const double dc2 = d2;
    const double sig_c = (double)R.core_sigma * m;
    const double sig_i = (double)R.inner_sigma * m;
    const double sig_o = (double)R.outer_sigma * m;
    const double Lc = std::exp(-dc2 / (2.0 * sig_c * sig_c));
    const double Li = std::exp(-dc2 / (2.0 * sig_i * sig_i));
    const double Lo = std::exp(-dc2 / (2.0 * sig_o * sig_o));

    const float uf = (float)ad, vf = (float)bd;                    /* device casts to float here */
    const double rho2 = ((double)uf * (double)uf) / ((double)c->rx * (double)c->rx) +
                        ((double)vf * (double)vf) / ((double)c->ry * (double)c->ry);
    const double rc = hypot((double)dxf, (double)dyf);
    double taper;
    if ((double)R.r_out_b <= (double)R.r_in_b + 1.0) {
        taper = 1.0;
    } else {
        const double span = fmax((double)R.r_out_b - (double)R.r_in_b, 1e-6);
        double t = ref_clamp01_d((rc - (double)R.r_in_b) / span);
        taper = 1.0 - t * t * (3.0 - 2.0 * t);
    }
    const double sp = (1.0 / (1.0 + rho2)) * taper;

    const double iv_v = (double)c->intensity * vis;
    const double iv_o = (double)c->intensity * veil;
    const double er = iv_v * (Lc * c->core_rgb[0] + Li * c->inner_weight * c->inner_rgb[0] +
                              sp * c->bounce_strength * c->bounce_rgb[0])
                    + iv_o * (Lo * c->outer_weight * c->outer_rgb[0]);
    const double eg = iv_v * (Lc * c->core_rgb[1] + Li * c->inner_weight * c->inner_rgb[1] +
                              sp * c->bounce_strength * c->bounce_rgb[1])
                    + iv_o * (Lo * c->outer_weight * c->outer_rgb[1]);
    const double eb = iv_v * (Lc * c->core_rgb[2] + Li * c->inner_weight * c->inner_rgb[2] +
                              sp * c->bounce_strength * c->bounce_rgb[2])
                    + iv_o * (Lo * c->outer_weight * c->outer_rgb[2]);

    const double k_eff = (double)R.k_eff, cap = 0.995;
    const bool emis_any = (er != 0.0 || eg != 0.0 || eb != 0.0);
    double cr = bR + er, cg = bG + eg, cb = bB + eb;
    if (emis_any) {
        const double span = cap - k_eff;
        if (cr > k_eff) { cr = k_eff + span * (1.0 - std::exp(-(cr - k_eff) / span)); if (!(cr < cap)) cr = cap - 1e-7; }
        if (cg > k_eff) { cg = k_eff + span * (1.0 - std::exp(-(cg - k_eff) / span)); if (!(cg < cap)) cg = cap - 1e-7; }
        if (cb > k_eff) { cb = k_eff + span * (1.0 - std::exp(-(cb - k_eff) / span)); if (!(cb < cap)) cb = cap - 1e-7; }
    }

    if (!c->input_is_linear) {
        oR = ref_linear_to_srgb_d(cr); oG = ref_linear_to_srgb_d(cg); oB = ref_linear_to_srgb_d(cb);
    } else {
        oR = ref_clamp01_d(cr); oG = ref_clamp01_d(cg); oB = ref_clamp01_d(cb);
    }
}

/* ================================================================== */
/* Section a: parity across all 8 template combos x geometry stressors. */
/* ================================================================== */

static void run_parity_case(cudaStream_t s, int W, int H, const FditHalo3DConfig& cfg_base,
                            bool use_depth, bool use_occ, const char* tag) {
    const size_t n_rgb = (size_t)W * H * 3;
    const size_t n_hw = (size_t)W * H;

    FditHalo3DConfig cfg = cfg_base;
    cfg.has_head_depth = use_depth ? 1 : 0;

    std::vector<float> h_src(n_rgb), h_depth(n_hw), h_occ(n_hw);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = ((size_t)y * W + x) * 3;
            h_src[i + 0] = 0.35f + 0.3f * det_rand(x, y, 5);
            h_src[i + 1] = 0.35f + 0.3f * det_rand(x, y, 6);
            h_src[i + 2] = 0.35f + 0.3f * det_rand(x, y, 7);
            h_depth[(size_t)y * W + x] = 0.4f + 0.4f * det_rand(x, y, 8);
            h_occ[(size_t)y * W + x]   = det_rand(x, y, 9) * 0.9f;
        }
    }

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_oop = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_ip  = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dep = use_depth ? dev_alloc_bytes(n_hw * sizeof(float)) : nullptr;
    float* d_occ = use_occ ? dev_alloc_bytes(n_hw * sizeof(float)) : nullptr;
    if (!d_src || !d_oop || !d_ip || (use_depth && !d_dep) || (use_occ && !d_occ)) {
        CHECK(false, "parity cudaMalloc"); return;
    }
    upload_f32(d_src, h_src);                          /* rule: x sizeof(T) */
    upload_f32(d_oop, h_src);
    upload_f32(d_ip, h_src);
    if (use_depth) upload_f32(d_dep, h_depth);
    if (use_occ)   upload_f32(d_occ, h_occ);

    const float* dep_arg = use_depth ? d_dep : nullptr;
    const float* occ_arg = use_occ ? d_occ : nullptr;

    std::vector<float> h_oop_sol, h_oop_leg, h_ip_sol;

    /* SoL out-of-place render (env unset). */
    set_legacy_env(nullptr);
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_oop, dep_arg, occ_arg, W, H, &cfg, s) == 0, tag);
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "parity sync SoL OOP");
    download_f32(h_oop_sol, d_oop, n_rgb);

    /* Legacy out-of-place render into the SAME dst (the bitwise copy covers every element). */
    set_legacy_env("1");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_oop, dep_arg, occ_arg, W, H, &cfg, s) == 0, tag);
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "parity sync legacy OOP");
    download_f32(h_oop_leg, d_oop, n_rgb);

    /* SoL in-place render on a pristine copy of src. */
    set_legacy_env(nullptr);
    upload_f32(d_ip, h_src);
    CHECK(fdit_halo_3d_render_rgb_f32(d_ip, d_ip, dep_arg, occ_arg, W, H, &cfg, s) == 0, tag);
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "parity sync SoL in-place");
    download_f32(h_ip_sol, d_ip, n_rgb);

    /* --- parity vs legacy: tol <= 1e-4 over every pixel/channel --- */
    CHECK(buf_max_abs_diff(h_oop_sol, h_oop_leg) <= 1e-4, "parity SoL vs legacy <= 1e-4");

    /* --- OOP == in-place bit-exactness (per-pixel independent deterministic math) --- */
    CHECK(buf_bit_equal(h_oop_sol, h_ip_sol), "parity SoL OOP bit-equal to in-place");

    /* --- exact 0-ULP outside-ROI identity for both paths --- */
    int x0, x1, y0, y1;
    roi_rect(cfg, W, H, x0, x1, y0, y1);
    bool outside_ok = true;
    for (int gy = 0; gy < H && outside_ok; ++gy) {
        for (int gx = 0; gx < W; ++gx) {
            if (gx >= x0 && gx < x1 && gy >= y0 && gy < y1) continue;
            const size_t i = ((size_t)gy * W + gx) * 3;
            for (int k = 0; k < 3; ++k) {
                uint32_t a, b;
                std::memcpy(&a, &h_oop_sol[i + k], sizeof(a));
                std::memcpy(&b, &h_src[i + k], sizeof(b));
                if (a != b) { outside_ok = false; break; }   /* rule: raw uint32_t bit compare */
            }
            if (!outside_ok) break;
        }
    }
    CHECK(outside_ok, "parity exact 0-ULP outside-ROI bits preserved (OOP SoL)");

    /* --- FP64 CPU reference parity inside the ROI: tol <= 1e-3 --- */
    RefCtx R;
    ref_make_ctx(R, &cfg, h_src.data(), use_depth ? h_depth.data() : nullptr,
                 use_occ ? h_occ.data() : nullptr, W);
    double max_ref_err = 0.0;
    for (int gy = y0; gy < y1; ++gy) {
        for (int gx = x0; gx < x1; ++gx) {
            double rr, rg, rb;
            ref_render_pixel(R, gx, gy, rr, rg, rb);
            const size_t i = ((size_t)gy * W + gx) * 3;
            max_ref_err = fmax(max_ref_err, fabs((double)h_oop_sol[i + 0] - rr));
            max_ref_err = fmax(max_ref_err, fabs((double)h_oop_sol[i + 1] - rg));
            max_ref_err = fmax(max_ref_err, fabs((double)h_oop_sol[i + 2] - rb));
        }
    }
    CHECK(max_ref_err <= 1e-3, "parity SoL vs FP64 CPU reference <= 1e-3 inside ROI");

    cudaFree(d_src); cudaFree(d_oop); cudaFree(d_ip);
    if (d_dep) cudaFree(d_dep);
    if (d_occ) cudaFree(d_occ);
}

static void test_parity_combos(cudaStream_t s) {
    const int W = 128, H = 96;

    struct CaseDef { FditHalo3DConfig cfg; const char* tag; };
    std::vector<CaseDef> cases(5);

    fdit_halo_3d_default_config(&cases[0].cfg);        /* tilted eccentric sRGB */
    cases[0].cfg.rx = 90.0f; cases[0].cfg.ry = 40.0f; cases[0].cfg.tilt_deg = 23.0f;
    cases[0].cfg.cx = (float)(W / 2); cases[0].cfg.cy = (float)(H / 2);
    cases[0].tag = "parity tilted sRGB";

    cases[1].cfg = cases[0].cfg; cases[1].cfg.input_is_linear = 1;   /* linear mode */
    cases[1].tag = "parity tilted linear";

    fdit_halo_3d_default_config(&cases[2].cfg);        /* extreme aspect: forces fallback repair */
    cases[2].cfg.rx = 200.0f; cases[2].cfg.ry = 6.0f; cases[2].cfg.tilt_deg = 0.0f;
    cases[2].cfg.cx = (float)(W / 2); cases[2].cfg.cy = (float)(H / 2);
    cases[2].tag = "parity extreme-aspect fallback";

    fdit_halo_3d_default_config(&cases[3].cfg);        /* tilted extreme stress */
    cases[3].cfg.rx = 340.0f; cases[3].cfg.ry = 5.0f; cases[3].cfg.tilt_deg = 67.0f;
    cases[3].cfg.cx = (float)(W / 2); cases[3].cfg.cy = (float)(H / 2);
    cases[3].tag = "parity tilted extreme stress";

    fdit_halo_3d_default_config(&cases[4].cfg);        /* edge-clipped ROI near the corner */
    cases[4].cfg.rx = 60.0f; cases[4].cfg.ry = 25.0f; cases[4].cfg.tilt_deg = -30.0f;
    cases[4].cfg.cx = 8.0f; cases[4].cfg.cy = 6.0f;
    cases[4].tag = "parity edge-clipped ROI";

    for (const CaseDef& cd : cases) {
        for (int combo = 0; combo < 8; ++combo) {      /* all 8 template combos */
            const bool lin = (combo & 1) != 0;         /* sRGB / linear */
            const bool dep = (combo & 2) != 0;         /* depth / no-depth */
            const bool occ = (combo & 4) != 0;         /* occ / no-occ */
            FditHalo3DConfig c = cd.cfg;
            c.input_is_linear = lin ? 1 : 0;
            char tag[160];
            std::snprintf(tag, sizeof(tag), "%s combo=%d lin=%d dep=%d occ=%d rc==0",
                          cd.tag, combo, (int)lin, (int)dep, (int)occ);
            run_parity_case(s, W, H, c, dep, occ, tag);
        }
    }
}

/* ================================================================== */
/* Section b: identity contract + hostile NaN/Inf/extreme inputs.       */
/* ================================================================== */

static void test_identity(cudaStream_t s) {
    const int W = 96, H = 72;
    const size_t n_rgb = (size_t)W * H * 3;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = 24.0f; cfg.ry = 11.0f; cfg.tilt_deg = 12.0f;
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);

    std::vector<float> h_src(n_rgb);
    for (size_t i = 0; i < n_rgb; ++i) h_src[i] = det_rand((int)i % W, (int)i / W, 11);

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dst = dev_alloc_bytes(n_rgb * sizeof(float));
    if (!d_src || !d_dst) { CHECK(false, "identity cudaMalloc"); return; }
    upload_f32(d_src, h_src);

    for (int legacy = 0; legacy < 2; ++legacy) {
        set_legacy_env(legacy ? "1" : nullptr);
        const char* tagp = legacy ? "identity legacy" : "identity SoL";

        /* intensity == 0 in-place: touch ZERO pixels (NaN poison retained). */
        FditHalo3DConfig z = cfg; z.intensity = 0.0f;
        CHECK(cudaMemset(d_dst, 0xFF, n_rgb * sizeof(float)) == cudaSuccess, "identity poison dst NaN pattern");
        CHECK(fdit_halo_3d_render_rgb_f32(d_dst, d_dst, nullptr, nullptr, W, H, &z, s) == 0, tagp);
        CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity sync");
        std::vector<float> h_z;
        download_f32(h_z, d_dst, n_rgb);
        bool all_nan = true;
        for (size_t i = 0; i < n_rgb; ++i) {
            uint32_t bits;                                                  /* rule: NaN bits via uint32_t */
            std::memcpy(&bits, &h_z[i], sizeof(bits));
            const bool nan_bits = ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
            if (!std::isnan(h_z[i]) || !nan_bits) { all_nan = false; break; }   /* rule: std::isnan */
        }
        CHECK(all_nan, "identity intensity==0 in-place touches ZERO pixels (NaN poison retained)");

        /* Empty ROI out-of-place: still delivers a bitwise src -> dst copy. */
        FditHalo3DConfig far = cfg; far.cx = -1.0e6f;                      /* ROI completely off-image */
        CHECK(cudaMemset(d_dst, 0x7F, n_rgb * sizeof(float)) == cudaSuccess, "identity poison dst before empty-ROI OOP");
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &far, s) == 0, tagp);
        CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity sync");
        std::vector<float> h_z2;
        download_f32(h_z2, d_dst, n_rgb);
        CHECK(buf_bit_equal(h_z2, h_src), "identity empty-ROI OOP still delivers bitwise src->dst copy");

        /* Empty ROI in-place: zero-touch with poison retained. */
        CHECK(cudaMemset(d_dst, 0xFF, n_rgb * sizeof(float)) == cudaSuccess, "identity re-poison dst NaN pattern");
        CHECK(fdit_halo_3d_render_rgb_f32(d_dst, d_dst, nullptr, nullptr, W, H, &far, s) == 0, tagp);
        CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity sync");
        download_f32(h_z, d_dst, n_rgb);
        all_nan = true;
        for (size_t i = 0; i < n_rgb; ++i) {
            uint32_t bits;
            std::memcpy(&bits, &h_z[i], sizeof(bits));
            const bool nan_bits = ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
            if (!std::isnan(h_z[i]) || !nan_bits) { all_nan = false; break; }
        }
        CHECK(all_nan, "identity empty ROI in-place touches ZERO pixels (NaN poison retained)");

        /* intensity == 0 out-of-place: bitwise copy only. */
        upload_f32(d_dst, h_src);                                          /* pristine baseline */
        CHECK(cudaMemset(d_dst, 0x7F, n_rgb * sizeof(float)) == cudaSuccess, "identity poison dst before intensity-0 OOP");
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &z, s) == 0, tagp);
        CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity sync");
        download_f32(h_z2, d_dst, n_rgb);
        CHECK(buf_bit_equal(h_z2, h_src), "identity intensity==0 OOP delivers bitwise src->dst copy");
    }

    cudaFree(d_src); cudaFree(d_dst);
}

static void test_hostile(cudaStream_t s) {
    const int W = 112, H = 88;
    const size_t n_rgb = (size_t)W * H * 3;
    const size_t n_hw = (size_t)W * H;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = 40.0f; cfg.ry = 18.0f; cfg.tilt_deg = 19.0f;
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);
    cfg.has_head_depth = 1;

    std::vector<float> h_src(n_rgb), h_depth(n_hw), h_occ(n_hw);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = ((size_t)y * W + x) * 3;
            h_src[i + 0] = det_rand(x, y, 21);
            h_src[i + 1] = det_rand(x, y, 22);
            h_src[i + 2] = det_rand(x, y, 23);
            h_depth[(size_t)y * W + x] = det_rand(x, y, 24);
            h_occ[(size_t)y * W + x]   = det_rand(x, y, 25) * 0.9f;
        }
    }
    /* Hostile raw patterns (NaN/Inf payloads) + extreme finite values inside and outside the ROI. */
    inject_patterns(h_src, 0x7FC01234u);
    inject_patterns(h_depth, 0x7FA0ABCDu);
    inject_patterns(h_occ, 0x7FC0EF01u);
    const float extremes[6] = { 1e30f, -1e30f, 3.0e38f, -3.0e38f, 1e-45f, -1e-45f };
    for (int k = 0; k < 6; ++k) {
        const int px = 10 + k * 13, py = 7 + k * 11;                      /* spread across the frame */
        const size_t i = ((size_t)py * W + px) * 3;
        h_src[i + 0] = extremes[k]; h_src[i + 1] = extremes[(k + 1) % 6]; h_src[i + 2] = extremes[(k + 2) % 6];
    }

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dst = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dep = dev_alloc_bytes(n_hw * sizeof(float));
    float* d_occ = dev_alloc_bytes(n_hw * sizeof(float));
    if (!d_src || !d_dst || !d_dep || !d_occ) { CHECK(false, "hostile cudaMalloc"); return; }
    upload_f32(d_src, h_src);                          /* rule: x sizeof(T) */
    upload_f32(d_dep, h_depth);
    upload_f32(d_occ, h_occ);

    int x0, x1, y0, y1;
    roi_rect(cfg, W, H, x0, x1, y0, y1);

    for (int legacy = 0; legacy < 2; ++legacy) {
        set_legacy_env(legacy ? "1" : nullptr);
        const char* tagp = legacy ? "hostile legacy" : "hostile SoL";

        /* Out-of-place: all outputs finite; outside-ROI raw bits preserved incl. NaN payloads. */
        CHECK(cudaMemset(d_dst, 0xFF, n_rgb * sizeof(float)) == cudaSuccess, "hostile poison dst");
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, d_dep, d_occ, W, H, &cfg, s) == 0, tagp);
        CHECK(cudaStreamSynchronize(s) == cudaSuccess, "hostile sync OOP");
        std::vector<float> h_out;
        download_f32(h_out, d_dst, n_rgb);
        CHECK(scan_all_finite(h_out.data(), n_rgb), "hostile OOP: every output channel finite (std::isnan + isfinite)");
        bool outside_ok = true;
        for (int gy = 0; gy < H && outside_ok; ++gy) {
            for (int gx = 0; gx < W; ++gx) {
                if (gx >= x0 && gx < x1 && gy >= y0 && gy < y1) continue;
                const size_t i = ((size_t)gy * W + gx) * 3;
                for (int k = 0; k < 3; ++k) {
                    uint32_t a, b;
                    std::memcpy(&a, &h_out[i + k], sizeof(a));
                    std::memcpy(&b, &h_src[i + k], sizeof(b));
                    if (a != b) { outside_ok = false; break; }   /* raw bit compare incl. NaN payloads */
                }
                if (!outside_ok) break;
            }
        }
        CHECK(outside_ok, "hostile OOP: exact outside-ROI raw bits preserved (incl. NaN payloads)");

        /* In-place: same contract -- zero pixels touched outside the ROI. */
        upload_f32(d_dst, h_src);
        CHECK(fdit_halo_3d_render_rgb_f32(d_dst, d_dst, d_dep, d_occ, W, H, &cfg, s) == 0, tagp);
        CHECK(cudaStreamSynchronize(s) == cudaSuccess, "hostile sync in-place");
        download_f32(h_out, d_dst, n_rgb);
        CHECK(scan_all_finite(h_out.data(), n_rgb), "hostile in-place: every output channel finite");
        outside_ok = true;
        for (int gy = 0; gy < H && outside_ok; ++gy) {
            for (int gx = 0; gx < W; ++gx) {
                if (gx >= x0 && gx < x1 && gy >= y0 && gy < y1) continue;
                const size_t i = ((size_t)gy * W + gx) * 3;
                for (int k = 0; k < 3; ++k) {
                    uint32_t a, b;
                    std::memcpy(&a, &h_out[i + k], sizeof(a));
                    std::memcpy(&b, &h_src[i + k], sizeof(b));
                    if (a != b) { outside_ok = false; break; }
                }
                if (!outside_ok) break;
            }
        }
        CHECK(outside_ok, "hostile in-place: exact outside-ROI raw bits preserved (zero pixels touched)");
    }

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_dep); cudaFree(d_occ);
}

/* ================================================================== */
/* Section c: dynamic legacy toggle + error-code parity.               */
/* ================================================================== */

static std::vector<int> run_err_battery(cudaStream_t s, int W, int H) {
    const size_t n_rgb = (size_t)W * H * 3;
    const size_t n_hw = (size_t)W * H;
    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dst = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_depth = dev_alloc_bytes(n_hw * sizeof(float));
    void* raw = nullptr;
    std::vector<int> rcs;
    if (!d_src || !d_dst || !d_depth || cudaMalloc(&raw, n_rgb * sizeof(float) + 64u) != cudaSuccess) {
        rcs.assign(16, -99); return rcs;
    }
    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);

    rcs.push_back(fdit_halo_3d_render_rgb_f32(nullptr, d_dst, nullptr, nullptr, W, H, &cfg, s));          /* -1 */
    rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, nullptr, nullptr, nullptr, W, H, &cfg, s));          /* -1 */
    rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, nullptr, s));          /* -1 */
    rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, 0, H, &cfg, s));             /* -2 */
    rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, -7, &cfg, s));            /* -2 */
    { FditHalo3DConfig m = cfg; m.rx = 0.0f;
      rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s)); }           /* -2 */
    { FditHalo3DConfig m = cfg; m.core_sigma = std::numeric_limits<float>::quiet_NaN();
      rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s)); }           /* -2 */
    { FditHalo3DConfig m = cfg; m.light_wrap = 1.5f;
      rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s)); }            /* -2 */
    { FditHalo3DConfig m = cfg; m.has_head_depth = 2;
      rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s)); }            /* -2 */
    { FditHalo3DConfig m = cfg; m.input_is_linear = -1;
      rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s)); }           /* -2 */
    { FditHalo3DConfig m = cfg; m.intensity = -0.5f;
      rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s)); }            /* -2 */
    float* off1 = reinterpret_cast<float*>(reinterpret_cast<char*>(raw) + 1);
    rcs.push_back(fdit_halo_3d_render_rgb_f32(off1, d_dst, nullptr, nullptr, W, H, &cfg, s));              /* -2 */
    float* off5 = reinterpret_cast<float*>(reinterpret_cast<char*>(raw) + 5);
    rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, off5, nullptr, nullptr, W, H, &cfg, s));              /* -2 */
    rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src + 3, d_src, nullptr, nullptr, W - 3, H, &cfg, s));     /* -2 partial overlap */
    rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_depth, d_depth, nullptr, W, H, &cfg, s));           /* -2 cross-size alias */
    rcs.push_back(fdit_halo_3d_render_rgb_f32(d_src, d_src, nullptr, nullptr, W, H, &cfg, s));              /* 0 exact in-place */

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_depth); cudaFree(raw);
    return rcs;
}

static void test_legacy_toggle(cudaStream_t s) {
    const int W = 96, H = 72;
    const size_t n_rgb = (size_t)W * H * 3;
    const size_t n_hw = (size_t)W * H;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = 30.0f; cfg.ry = 14.0f; cfg.tilt_deg = 27.0f;
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);
    cfg.has_head_depth = 1;

    std::vector<float> h_src(n_rgb), h_depth(n_hw), h_occ(n_hw);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t i = ((size_t)y * W + x) * 3;
            h_src[i] = 0.4f + 0.2f * det_rand(x, y, 31);
            h_src[i + 1] = 0.4f + 0.2f * det_rand(x, y, 32);
            h_src[i + 2] = 0.4f + 0.2f * det_rand(x, y, 33);
            h_depth[(size_t)y * W + x] = det_rand(x, y, 34);
            h_occ[(size_t)y * W + x] = det_rand(x, y, 35) * 0.9f;
        }

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_a = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dep = dev_alloc_bytes(n_hw * sizeof(float));
    float* d_occ = dev_alloc_bytes(n_hw * sizeof(float));
    if (!d_src || !d_a || !d_dep || !d_occ) { CHECK(false, "toggle cudaMalloc"); return; }
    upload_f32(d_src, h_src);                          /* rule: x sizeof(T) */
    upload_f32(d_dep, h_depth);
    upload_f32(d_occ, h_occ);

    std::vector<float> h_L, h_0, h_U;
    set_legacy_env("1");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_a, d_dep, d_occ, W, H, &cfg, s) == 0, "toggle legacy rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "toggle sync legacy");
    download_f32(h_L, d_a, n_rgb);

    set_legacy_env("0");                               /* any value other than "1" runs the SoL path */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_a, d_dep, d_occ, W, H, &cfg, s) == 0, "toggle env-0 rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "toggle sync env-0");
    download_f32(h_0, d_a, n_rgb);

    set_legacy_env(nullptr);                           /* unset also runs the SoL path */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_a, d_dep, d_occ, W, H, &cfg, s) == 0, "toggle unset rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "toggle sync unset");
    download_f32(h_U, d_a, n_rgb);

    CHECK(buf_bit_equal(h_0, h_U), "toggle: FDIT_HALO_3D_LEGACY=0 bit-identical to unset (both SoL)");
    CHECK(buf_max_abs_diff(h_L, h_U) <= 1e-4, "toggle: legacy vs SoL within 1e-4");

    /* Determinism: repeated calls under the same env are bit-identical. */
    std::vector<float> h_U2;
    set_legacy_env(nullptr);
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_a, d_dep, d_occ, W, H, &cfg, s) == 0, "toggle repeat rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "toggle sync repeat");
    download_f32(h_U2, d_a, n_rgb);
    CHECK(buf_bit_equal(h_U, h_U2), "toggle: SoL path deterministic across repeated calls");

    /* Full error-code parity between the two paths. */
    set_legacy_env("1");
    std::vector<int> rc_L = run_err_battery(s, W, H);
    set_legacy_env(nullptr);
    std::vector<int> rc_U = run_err_battery(s, W, H);
    CHECK(rc_L == rc_U, "toggle: error-code parity legacy vs SoL");
    const int expect[16] = { -1, -1, -1, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 0 };
    bool exp_ok = (rc_U.size() == 16u);
    for (size_t i = 0; exp_ok && i < 16u; ++i) exp_ok = (rc_U[i] == expect[i]);
    CHECK(exp_ok, "toggle: error codes match the documented -1/-2/0 contract");

    cudaFree(d_src); cudaFree(d_a); cudaFree(d_dep); cudaFree(d_occ);
}

/* ================================================================== */
/* Section d: CUDA Graph capture + poisoned replay x5 + 0 B VRAM leak.  */
/* ================================================================== */

static void test_graph_one(cudaStream_t s, bool legacy, const char* tag) {
    const int W = 96, H = 72;
    const size_t n_rgb = (size_t)W * H * 3;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    /* Small ellipse + small sigmas so half = max(rx,ry) + 4*outer_sigma stays below min(cx,cy)
     * and the tight ROI strictly excludes every frame corner (poison-retention contract). */
    cfg.rx = 6.0f; cfg.ry = 3.0f; cfg.tilt_deg = 15.0f;
    cfg.core_sigma = 0.5f;                              /* outer_sigma = 5 -> half = 26 < 36 */
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);

    std::vector<float> h_src(n_rgb);
    for (size_t i = 0; i < n_rgb; ++i) h_src[i] = det_rand((int)i % W, (int)i / W, 41);

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_ref = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_out = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_ip  = dev_alloc_bytes(n_rgb * sizeof(float));
    if (!d_src || !d_ref || !d_out || !d_ip) { CHECK(false, "graph cudaMalloc"); return; }
    upload_f32(d_src, h_src);                          /* rule: x sizeof(T) */

    set_legacy_env(legacy ? "1" : nullptr);

    /* Warm up once before any cudaMemGetInfo delta assertion (hygiene rule #4). */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_ref, nullptr, nullptr, W, H, &cfg, s) == 0, tag);
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "graph warm-up sync");
    std::vector<float> h_ref;
    download_f32(h_ref, d_ref, n_rgb);

    /* ---- OOP graph: poison -> capture -> instantiate -> warm launch -> 5 poisoned replays ---- */
    CHECK(cudaMemset(d_out, 0xFF, n_rgb * sizeof(float)) == cudaSuccess, "graph poison device output with NaN pattern before capture");
    cudaGraph_t graph = nullptr;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess, "graph begin capture OOP");
    const int32_t rc_cap = fdit_halo_3d_render_rgb_f32(d_src, d_out, nullptr, nullptr, W, H, &cfg, s);
    CHECK(rc_cap == 0, "graph: render inside capture returns rc==0 (capture-safe API)");
    CHECK(cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr, "graph end capture OOP");
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate OOP");

    CHECK(cudaGraphLaunch(exec, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess,
          "graph OOP warm-up launch succeeds");
    const size_t used0_oop = gpu_used_bytes();
    bool replay_ok = true;
    for (int i = 0; i < 5; ++i) {                      /* poisoned replay x5 */
        if (cudaGraphLaunch(exec, s) != cudaSuccess) replay_ok = false;
    }
    CHECK(replay_ok && cudaStreamSynchronize(s) == cudaSuccess, "5 OOP graph replays succeed after warm-up cycle");
    const size_t used1_oop = gpu_used_bytes();
    CHECK(used1_oop == used0_oop, "OOP graph: 0 B VRAM leak across warm-up + 5 repeated cycles");

    std::vector<float> h_replay;
    download_f32(h_replay, d_out, n_rgb);
    CHECK(buf_bit_equal(h_replay, h_ref), "OOP graph replay bit-exact vs direct render (poison fully overwritten)");

    if (graph) (void)cudaGraphDestroy(graph);
    if (exec) (void)cudaGraphExecDestroy(exec);

    /* ---- in-place graph: pristine src + poisoned corners -> capture -> 5 replays ---- */
    int x0, x1, y0, y1;
    roi_rect(cfg, W, H, x0, x1, y0, y1);
    CHECK(x0 > 0 && y0 > 0 && x1 < W && y1 < H, "graph in-place ROI excludes the frame corners");

    upload_f32(d_ip, h_src);
    std::vector<float> poison(4 * 3, 0.0f);            /* corner block: pixels (0..1, 0..1) */
    for (int k = 0; k < 4; ++k) {
        const uint32_t nb = 0x7FC0DEADu ^ (uint32_t)(k * 0x9E3779B9u);
        std::memcpy(&poison[k * 3 + 0], &nb, sizeof(nb));
        std::memcpy(&poison[k * 3 + 1], &nb, sizeof(nb));
        std::memcpy(&poison[k * 3 + 2], &nb, sizeof(nb));
    }
    cudaMemcpy(d_ip, poison.data(), poison.size() * sizeof(float), cudaMemcpyHostToDevice);   /* rule: x sizeof(T) */

    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess, "graph begin capture in-place");
    const int32_t rc_cap2 = fdit_halo_3d_render_rgb_f32(d_ip, d_ip, nullptr, nullptr, W, H, &cfg, s);
    CHECK(rc_cap2 == 0, "graph: in-place render inside capture returns rc==0");
    CHECK(cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr, "graph end capture in-place");
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate in-place");

    /* One warm-up launch from the pristine+poisoned state; the result must be bit-identical to a
     * direct in-place render of the same pristine buffer. */
    CHECK(cudaGraphLaunch(exec, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess,
          "graph in-place warm-up launch succeeds");
    std::vector<float> h_ip_direct;
    CHECK(cudaMemset(d_ref, 0xFF, n_rgb * sizeof(float)) == cudaSuccess,
          "graph poison d_ref with NaN pattern before direct in-place render");
    upload_f32(d_ref, h_src);                          /* reuse d_ref as the direct-render target */
    cudaMemcpy(d_ref, poison.data(), poison.size() * sizeof(float), cudaMemcpyHostToDevice);   /* mirror the d_ip corner poison so both buffers start from identical bits (rule: x sizeof(T)) */
    CHECK(fdit_halo_3d_render_rgb_f32(d_ref, d_ref, nullptr, nullptr, W, H, &cfg, s) == 0, tag);
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "graph direct in-place sync");
    download_f32(h_ip_direct, d_ref, n_rgb);
    std::vector<float> h_ip_graph;
    download_f32(h_ip_graph, d_ip, n_rgb);
    CHECK(buf_bit_equal(h_ip_graph, h_ip_direct), "in-place graph single-launch bit-exact vs direct in-place render");

    const size_t used0_ip = gpu_used_bytes();
    bool replay_ok2 = true;
    for (int i = 0; i < 5; ++i) {                      /* poisoned replay x5 */
        if (cudaGraphLaunch(exec, s) != cudaSuccess) replay_ok2 = false;
    }
    CHECK(replay_ok2 && cudaStreamSynchronize(s) == cudaSuccess, "5 in-place graph replays succeed after warm-up cycle");
    const size_t used1_ip = gpu_used_bytes();
    CHECK(used1_ip == used0_ip, "in-place graph: 0 B VRAM leak across warm-up + 5 repeated cycles");

    /* Corner poison bits must survive every replay (zero pixels touched outside the ROI). */
    download_f32(h_ip_graph, d_ip, n_rgb);
    bool corners_ok = true;
    for (int k = 0; k < 4; ++k) {
        for (int c = 0; c < 3; ++c) {
            uint32_t got, want;
            std::memcpy(&got, &h_ip_graph[k * 3 + c], sizeof(got));
            std::memcpy(&want, &poison[k * 3 + c], sizeof(want));
            if (got != want) corners_ok = false;      /* raw bit compare incl. NaN payloads */
        }
    }
    CHECK(corners_ok && std::isnan(h_ip_graph[0]), "in-place graph: corner NaN poison retained through all replays");

    if (graph) (void)cudaGraphDestroy(graph);
    if (exec) (void)cudaGraphExecDestroy(exec);
    cudaFree(d_src); cudaFree(d_ref); cudaFree(d_out); cudaFree(d_ip);
}

static void test_vram_leak(cudaStream_t s, bool legacy, const char* tag) {
    const int W = 80, H = 64;
    const size_t n_rgb = (size_t)W * H * 3;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = 18.0f; cfg.ry = 8.0f; cfg.tilt_deg = -9.0f;
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);

    std::vector<float> h_src(n_rgb);
    for (size_t i = 0; i < n_rgb; ++i) h_src[i] = det_rand((int)i % W, (int)i / W, 51);

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dst = dev_alloc_bytes(n_rgb * sizeof(float));
    if (!d_src || !d_dst) { CHECK(false, "leak cudaMalloc"); return; }
    upload_f32(d_src, h_src);                          /* rule: x sizeof(T) */

    set_legacy_env(legacy ? "1" : nullptr);

    /* Warm up once before any cudaMemGetInfo delta assertion (rule #4). */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, s) == 0, tag);
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "leak warm-up sync");

    const size_t used0 = gpu_used_bytes();
    bool ok = true;
    for (int i = 0; i < 3; ++i) {                      /* 0 B VRAM leak check x3 */
        if (fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, s) != 0) ok = false;
    }
    CHECK(ok && cudaStreamSynchronize(s) == cudaSuccess, "3 renders after warm-up succeed");
    const size_t used1 = gpu_used_bytes();
    CHECK(used1 == used0, "0 B VRAM leak across warm-up + 3 repeated cycles (cudaMemGetInfo delta == 0)");

    cudaFree(d_src); cudaFree(d_dst);
}

/* ================================================================== */
/* Section e: 26 MP honest ABBA benchmark.                             */
/* ================================================================== */

template<typename F>
static double bench_once_ms(cudaStream_t s, F&& f) {
    f();                                              /* untimed warm-up iteration */
    cudaStreamSynchronize(s);
    const auto t0 = std::chrono::steady_clock::now();
    f();
    cudaStreamSynchronize(s);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void run_abba_scenario(cudaStream_t s, const char* name, int W, int H,
                              const FditHalo3DConfig& cfg, bool in_place) {
    const size_t n_rgb = (size_t)W * H * 3;

    std::vector<float> h_src(n_rgb);
    for (int y = 0; y < H; y += 7)                     /* sparse fill: enough entropy, cheap upload */
        for (int x = 0; x < W; x += 5) {
            const size_t i = ((size_t)y * W + x) * 3;
            h_src[i] = det_rand(x, y, 61); h_src[i + 1] = det_rand(x, y, 62); h_src[i + 2] = det_rand(x, y, 63);
        }

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dst = dev_alloc_bytes(in_place ? sizeof(float) : n_rgb * sizeof(float));   /* in-place: alias src */
    if (!d_src || !d_dst) { CHECK(false, "bench cudaMalloc"); return; }
    upload_f32(d_src, h_src);                          /* rule: x sizeof(T) */
    if (!in_place) upload_f32(d_dst, h_src);

    auto do_legacy = [&]() {
        set_legacy_env("1");
        if (in_place) fdit_halo_3d_render_rgb_f32(d_src, d_src, nullptr, nullptr, W, H, &cfg, s);
        else          fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, s);
    };
    auto do_sol = [&]() {
        set_legacy_env(nullptr);
        if (in_place) fdit_halo_3d_render_rgb_f32(d_src, d_src, nullptr, nullptr, W, H, &cfg, s);
        else          fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, s);
    };

    do_legacy(); do_sol();                             /* warm both paths once before timing */
    cudaStreamSynchronize(s);

    double lmin = 1e30, smin = 1e30;
    for (int round = 0; round < 3; ++round) {          /* honest ABBA sequence per round */
        lmin = fmin(lmin, bench_once_ms(s, do_legacy));
        smin = fmin(smin, bench_once_ms(s, do_sol));
        smin = fmin(smin, bench_once_ms(s, do_sol));
        lmin = fmin(lmin, bench_once_ms(s, do_legacy));
    }

    std::printf("BENCH %-28s legacy=%8.3f ms  SoL=%8.3f ms  speedup=%5.2fx\n",
                name, lmin, smin, lmin / smin);
    CHECK(lmin > 0.0 && smin > 0.0 && std::isfinite(lmin / smin), "bench produced finite timings");

    cudaFree(d_src); cudaFree(d_dst);
}

static void test_bench_26mp(cudaStream_t s) {
    const int W = 6240, H = 4160;                      /* 26 MP portrait frame */

    FditHalo3DConfig portrait;                         /* full-frame portrait halo ROI */
    fdit_halo_3d_default_config(&portrait);
    portrait.cx = (float)(W / 2); portrait.cy = (float)(H / 2);
    portrait.rx = 1500.0f; portrait.ry = 2600.0f; portrait.tilt_deg = 8.0f;
    portrait.core_sigma = 14.0f;

    FditHalo3DConfig large;                            /* large ROI */
    fdit_halo_3d_default_config(&large);
    large.cx = (float)(W / 2); large.cy = (float)(H / 2);
    large.rx = 900.0f; large.ry = 700.0f; large.tilt_deg = 0.0f;
    large.core_sigma = 12.0f;

    FditHalo3DConfig small_roi;                        /* OOP copy-dominant */
    fdit_halo_3d_default_config(&small_roi);
    small_roi.cx = (float)(W / 2); small_roi.cy = (float)(H / 2);
    small_roi.rx = 60.0f; small_roi.ry = 25.0f; small_roi.tilt_deg = 12.0f;

    run_abba_scenario(s, "26MP full-frame portrait ROI", W, H, portrait, false);
    run_abba_scenario(s, "26MP large ROI OOP",           W, H, large, false);
    run_abba_scenario(s, "26MP OOP copy-dominant",       W, H, small_roi, false);
    run_abba_scenario(s, "26MP in-place render-dom",     W, H, large, true);
}

/* ================================================================== */

int main() {
    std::printf("== fdit-w31i halo-3d Speed-of-Light test suite ==\n");

    ref_build_table();

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess) dev_count = 0;
    if (dev_count > 0) {
        cudaStream_t stream = nullptr;
        CHECK(cudaStreamCreate(&stream) == cudaSuccess, "test stream create");
        test_parity_combos(stream);                    /* all 8 combos x geometry stressors */
        test_identity(stream);                         /* intensity==0 / empty-ROI identity bits */
        test_hostile(stream);                          /* NaN/Inf/extreme inputs inside ROI */
        test_legacy_toggle(stream);                    /* dynamic toggle + error-code parity */
        test_graph_one(stream, false, "graph SoL");   /* capture + poisoned replay x5 + leak */
        test_graph_one(stream, true, "graph legacy");
        test_vram_leak(stream, false, "leak SoL");    /* 0 B VRAM leak check x3 */
        test_vram_leak(stream, true, "leak legacy");
        test_bench_26mp(stream);                       /* honest ABBA benchmark */
        if (stream) cudaStreamDestroy(stream);
    } else {
        std::printf("SKIP GPU sections no CUDA device visible\n");
    }

    std::printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}