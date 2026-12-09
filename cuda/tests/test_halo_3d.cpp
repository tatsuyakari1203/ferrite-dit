/*
 * Ferrite-DiT Wave FD-W16a — Fused Physical 3D-Occluded Smooth Optical Angel-Halo test suite
 * (FP64 parity + bit-exact identity + physics invariants + fail-closed + CUDA Graph + benchmark).
 *
 *   a) Independent FP64 CPU reference parity for fdit_halo_3d_render_rgb_f32: tilted eccentric
 *      ellipse rx=120 ry=28 tilt=23deg in sRGB and linear modes, with/without depth & occluder
 *      maps, a high-eccentricity rx=200 ry=6 config that forces the anchor-repair fallback deep
 *      inside the ROI, and an rx=340 ry=5 tilt=67deg stress config; centers placed on exact image
 *      origins so the (cx,cy) guard pixel is exercised. The reference finds the nearest curve
 *      parameter by dense independent sampling (never sharing the GPU Halley/anchor code), so the
 *      comparison validates the geometry itself. max_err < 2e-3 over every in-ROI channel; every
 *      out-of-ROI pixel must additionally be 0-ULP bit-exact against the source.
 *   b) Bit-exact 0-ULP outside-ROI & intensity==0 identity (in-place and out-of-place), including
 *      NaN payload preservation through the bitwise copy path, empty-ROI no-ops, and
 *      out-of-place == in-place render determinism.
 *   c) Physics: depth occlusion attenuates veiled pixels monotonically vs unoccluded, occ=zeros is
 *      bit-identical to occ=NULL, light_wrap=0.5 is bit-identical to light_wrap=0.08 (the documented
 *      0.08 cap), and the gated C1 soft shoulder keeps every channel < 0.995 even at intensity=10.
 *   d) Fail-closed guards (-1 NULL / -2 bad dims/cfg/misalignment/partial overlap/cross-size alias).
 *   e) CUDA Graph capture & replay bit-exactness with poisoned outputs + in-place poison retention
 *      outside the ROI + 0 B VRAM leak over 3 warm cycles (cudaMemGetInfo delta == 0 after warm-up).
 *   f) 26 MP (6240 x 4160, rx=360 ry=110 core_sigma=12) warm in-place benchmark < 5.0 ms.
 *
 * Test hygiene: all device memory goes through cudaMalloc + cudaMemcpyHostToDevice (host vector
 * .data() is never passed to a kernel); every cudaMemcpy byte count is multiplied by sizeof(T);
 * device output buffers are poisoned before CUDA Graph capture & replay; one warm-up cycle runs
 * before any cudaMemGetInfo delta assertion; NaN checks use std::isnan plus uint32_t bit inspection.
 */

#include "fdit_halo_3d.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
        if (!std::isfinite(v[i]) || f32_is_nan_bits(v[i]) || std::isnan(v[i])) return false;
    }
    return true;
}

static bool buf_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;   /* 0-ULP incl. NaN payloads */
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

/* Sprinkle raw 32-bit patterns (NaN/Inf payloads included) into sparse float slots of any buffer so
 * both the sanitize-to-0 path and the bitwise-copy payload preservation path get exercised. */
static void inject_patterns(std::vector<float>& v, uint32_t pat_base) {
    const uint32_t pats[4] = { pat_base, pat_base ^ 0x80000000u, 0x7FC0DEADu, 0x7FA1D00Du };
    for (size_t i = 0; i < v.size(); i += 997) {          /* every ~997th float slot */
        const uint32_t p = pats[(i / 997) & 3u];
        std::memcpy(&v[i], &p, sizeof(p));
    }
}

size_t gpu_used_bytes() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* ================================================================== */
/* Independent FP64 CPU reference (dense-sampling nearest curve point). */
/* ================================================================== */

/* Coarse angle table over [0, pi/2] shared by every reference pixel (host-side only). */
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

/* Brute-force nearest-curve-parameter search in folded Q1 space: dense grid scan + two narrowing
 * refinement rounds (~2e-5 rad resolution). Completely independent of the GPU Halley/anchor/
 * fallback code path. Writes theta_q1 in [0, pi/2] and the squared distance d2 to the curve. */
static void ref_theta_q1(double pa, double pb, double rx, double ry, double& thq, double& d2) {
    auto gval = [&](double t) {
        const double c = std::cos(t), s = std::sin(t);
        const double dx = rx * c - pa, dy = ry * s - pb;
        return dx * dx + dy * dy;
    };

    /* Exact (0,0) guard mirroring the device contract: minor-axis end. */
    if (pa == 0.0 && pb == 0.0) {
        thq = (rx >= ry) ? (TEST_PI * 0.5) : 0.0;
        d2 = gval(thq);
        return;
    }

    /* Coarse scan on the precomputed table. */
    const double step = (TEST_PI * 0.5) / REF_N;
    double bestv = gval(0.0); int bi = 0;
    for (int i = 1; i <= REF_N; ++i) {
        const double dx = rx * g_tab_cos[i] - pa, dy = ry * g_tab_sin[i] - pb;
        const double v = dx * dx + dy * dy;
        if (v < bestv) { bestv = v; bi = i; }
    }

    double lo = (bi > 0 ? bi - 1 : 0) * step;
    double hi = (bi < REF_N ? bi + 1 : REF_N) * step;

    /* Three narrowing rounds of 32 sub-samples each around the running best sample (~4e-7 rad:
     * tight enough that the reference d2 never disagrees with a converged kernel root by more
     * than a fraction of a pixel on extreme-aspect ellipses). */
    double bt_best = bi * step, bv_best = bestv;   /* seed with the best grid sample itself (bi*step), not the bracket lo */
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

/* Per-config reference context: every derived constant mirrors the library host-side computation
 * bit-for-bit (same float ops, same promoted literals, same double trig expression). */
struct RefCtx {
    const FditHalo3DConfig* c;
    double ct, st_;                                  /* cos/sin of tilt in radians */
    float k_eff, wrap_cap, soft;                     /* derived scalars (float mirrors) */
    float r_in_b, r_out_b;                           /* bounce taper band */
    float core_sigma, inner_sigma, outer_sigma;      /* layer sigmas before thickness modulation */
    const float* h_src;                              /* host source RGB triplets or nullptr */
    const float* h_depth;                            /* host depth map or nullptr */
    const float* h_occ;                              /* host occluder map or nullptr */
    int W;
};

static double ref_fin_f(float v) { return std::isfinite(v) ? (double)v : 0.0; }   /* sanitize mirror */
static double ref_clamp01_d(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

/* IEC 61966-2-1 mirrors with the exact float constants of the device helpers promoted to double. */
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
    /* Identical expression to the library host code -> bit-identical doubles on this toolchain. */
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

/* Full per-pixel reference render mirroring the documented contract in FP64. Returns false never;
 * outputs are the final clamped/encoded display-referred channels. */
static void ref_render_pixel(const RefCtx& R, int gx, int gy, double& out_r, double& out_g, double& out_b) {
    const FditHalo3DConfig* c = R.c;
    const int64_t di = (int64_t)gy * R.W + gx;
    const int64_t base = di * 3;

    /* --- source RGB sanitize + decode --- */
    double bR = ref_fin_f(R.h_src[base + 0]);
    double bG = ref_fin_f(R.h_src[base + 1]);
    double bB = ref_fin_f(R.h_src[base + 2]);
    if (!c->input_is_linear) {
        bR = ref_srgb_to_linear_d(bR); bG = ref_srgb_to_linear_d(bG); bB = ref_srgb_to_linear_d(bB);
    }

    /* --- geometry: exact mirror of the kernel's float deltas + double rotation/branch coords --- */
    const float dxf = (float)gx - c->cx;                      /* same float op as the kernel */
    const float dyf = (float)gy - c->cy;
    const double ad = (double)dxf * R.ct + (double)dyf * R.st_;
    const double bd = -(double)dxf * R.st_ + (double)dyf * R.ct;
    const float paf = std::fabs((float)ad), pbf = std::fabs((float)bd);   /* kernel fabsf((float)a,b) */

    double thq, d2;
    ref_theta_q1((double)paf, (double)pbf, (double)c->rx, (double)c->ry, thq, d2);

    /* Quadrant unfold from the double branch coords (identical decisions to the kernel). */
    double th;
    if (ad >= 0.0 && bd >= 0.0)      th = thq;
    else if (ad < 0.0 && bd >= 0.0)  th = TEST_PI - thq;
    else if (ad < 0.0 && bd < 0.0)   th = TEST_PI + thq;
    else                             th = 2.0 * TEST_PI - thq;

    const double sth = std::sin(th);

    /* --- thickness modulation: sigmoid(-2*sin(theta)) == 1/(1+exp(+2*sin(theta))) --- */
    const double m = (double)c->thickness_back_ratio +
                     ((double)c->thickness_front_ratio - (double)c->thickness_back_ratio) *
                     (1.0 / (1.0 + std::exp(2.0 * sth)));

    /* --- visibility --- */
    double vis_d = 1.0;
    if (R.h_depth && c->has_head_depth == 1) {
        const float draw = R.h_depth[di];
        const bool dfok = std::isfinite(draw);
        const double dm = dfok ? (double)draw : 0.0;
        const double z_halo = (double)c->head_depth + (double)c->halo_depth_tilt * sth;
        vis_d = dfok ? (1.0 / (1.0 + std::exp(-(dm - (z_halo - (double)c->depth_margin)) / (double)R.soft)))
                     : 1.0;
    }
    double vis_o = 1.0;
    if (R.h_occ) vis_o = 1.0 - ref_clamp01_d(ref_fin_f(R.h_occ[di]));
    const double vis = fmin(vis_d, vis_o);
    const double veil = ref_clamp01_d(vis + (double)R.wrap_cap * (1.0 - vis));

    /* --- emission: 3 Gaussian layers + inverse-square bounce spill.
       3P parity split: core/inner/bounce scale with raw vis; ONLY the outer layer uses veil. --- */
    const double iv_v = (double)c->intensity * vis;      /* core + inner + bounce */
    const double iv_o = (double)c->intensity * veil;     /* outer layer only */
    const double sig_c = (double)R.core_sigma * m;
    const double sig_i = (double)R.inner_sigma * m;
    const double sig_o = (double)R.outer_sigma * m;
    const double Lc = std::exp(-d2 / (2.0 * sig_c * sig_c));
    const double Li = std::exp(-d2 / (2.0 * sig_i * sig_i));
    const double Lo = std::exp(-d2 / (2.0 * sig_o * sig_o));

    /* Bounce: exact float mirror of the kernel's rho2/taper expressions, then FP64 arithmetic. */
    const float uf = (float)ad, vf = (float)bd;                                       /* kernel float casts */
    const float rho2_f = (uf * uf) / (c->rx * c->rx) + (vf * vf) / (c->ry * c->ry);   /* kernel float ops */
    const double rho2 = (double)rho2_f;
    const float rc_f = std::hypotf(dxf, dyf);                          /* kernel: hypotf(dxf,dyf) */
    const bool degen_f = (R.r_out_b <= R.r_in_b + 1.0f);               /* kernel degenerate-band check */
    double ss = 0.0;                                 /* degenerate band -> taper == 1 -> ss == 0 */
    if (!degen_f) {
        const float span_f = fmaxf(R.r_out_b - R.r_in_b, 1e-6f);      /* kernel span guard mirror */
        double t_ss = ((double)rc_f - (double)R.r_in_b) / (double)span_f;
        t_ss = ref_clamp01_d(t_ss);
        ss = t_ss * t_ss * (3.0 - 2.0 * t_ss);
    }
    const double sp = (1.0 / (1.0 + rho2)) * (1.0 - ss);

    const double iw = (double)c->inner_weight, ow = (double)c->outer_weight;
    const double bs = (double)c->bounce_strength;
    const double er = iv_v * (Lc * (double)c->core_rgb[0] + Li * iw * (double)c->inner_rgb[0] +
                              sp * bs * (double)c->bounce_rgb[0])
                    + iv_o * (Lo * ow * (double)c->outer_rgb[0]);
    const double eg = iv_v * (Lc * (double)c->core_rgb[1] + Li * iw * (double)c->inner_rgb[1] +
                              sp * bs * (double)c->bounce_rgb[1])
                    + iv_o * (Lo * ow * (double)c->outer_rgb[1]);
    const double eb = iv_v * (Lc * (double)c->core_rgb[2] + Li * iw * (double)c->inner_rgb[2] +
                              sp * bs * (double)c->bounce_rgb[2])
                    + iv_o * (Lo * ow * (double)c->outer_rgb[2]);

    /* --- scene-linear composite + gated C1 exponential soft shoulder:
       y = k_eff + span*(1 - exp(-(x-k_eff)/span)), span = cap - k_eff (> 0 since k_eff <= 0.9). --- */
    const double k_eff = (double)R.k_eff, cap = (double)0.995f;
    const bool emis_any = (er != 0.0 || eg != 0.0 || eb != 0.0);
    double cr = bR + er, cg = bG + eg, cb = bB + eb;
    if (emis_any) {
        const double span = (double)(0.995f - R.k_eff);   /* kernel float subtraction mirror */
        /* Same strict-sub-cap saturation guard as the kernel (fires iff the result hits cap exactly). */
        if (cr > k_eff) { cr = k_eff + span * (1.0 - std::exp(-(cr - k_eff) / span)); if (!(cr < cap)) cr = cap - 1e-7; }
        if (cg > k_eff) { cg = k_eff + span * (1.0 - std::exp(-(cg - k_eff) / span)); if (!(cg < cap)) cg = cap - 1e-7; }
        if (cb > k_eff) { cb = k_eff + span * (1.0 - std::exp(-(cb - k_eff) / span)); if (!(cb < cap)) cb = cap - 1e-7; }
    }

    /* --- encode / clamp --- */
    if (!c->input_is_linear) {
        out_r = ref_linear_to_srgb_d(cr); out_g = ref_linear_to_srgb_d(cg); out_b = ref_linear_to_srgb_d(cb);
    } else {
        out_r = ref_clamp01_d(cr); out_g = ref_clamp01_d(cg); out_b = ref_clamp01_d(cb);
    }
}

/* Host-side mirror of the library's tight-ROI computation (identical ops/order/clamps). */
static void ref_roi(const FditHalo3DConfig& c, int W, int H, int& x0o, int& x1o, int& y0o, int& y1o) {
    const float os_f = c.outer_sigma_mult * c.core_sigma;      /* float multiply mirror of P.outer_sigma */
    double half_d = fmax((double)c.rx, (double)c.ry) + 4.0 * (double)os_f;
    half_d = fmin(fmax(half_d, 0.0), 1e15);
    const double cxd = fmin(fmax((double)c.cx, -1e15), 1e15);
    const double cyd = fmin(fmax((double)c.cy, -1e15), 1e15);
    int64_t xa = (int64_t)std::floor(cxd - half_d); if (xa < 0) xa = 0; if (xa > W) xa = W;
    int64_t xb = (int64_t)std::ceil(cxd + half_d) + 1; if (xb < xa) xb = xa; if (xb > W) xb = W;
    int64_t ya = (int64_t)std::floor(cyd - half_d); if (ya < 0) ya = 0; if (ya > H) ya = H;
    int64_t yb = (int64_t)std::ceil(cyd + half_d) + 1; if (yb < ya) yb = ya; if (yb > H) yb = H;
    x0o = (int)xa; x1o = (int)xb; y0o = (int)ya; y1o = (int)yb;
}

/* ================================================================== */
/* Section: default config & struct layout (CPU-only).                 */
/* ================================================================== */

static void test_default_config() {
    CHECK(sizeof(FditHalo3DConfig) == 132, "FditHalo3DConfig sizeof == 132");
    CHECK(alignof(FditHalo3DConfig) == 4, "FditHalo3DConfig alignof == 4");

    fdit_halo_3d_default_config(nullptr);                    /* NULL-safe no-op: must not crash */
    ++g_pass;

    FditHalo3DConfig c;
    std::memset(&c, 0x7F, sizeof(c));                        /* poison every byte first */
    fdit_halo_3d_default_config(&c);
    CHECK(c.cx == 0.0f && c.cy == 0.0f, "default cx/cy");
    CHECK(c.rx == 120.0f && c.ry == 35.0f && c.tilt_deg == 0.0f, "default rx/ry/tilt");
    CHECK(c.core_sigma == 6.0f, "default core_sigma");
    CHECK(c.core_rgb[0] == 1.0f && c.core_rgb[1] == 0.96f && c.core_rgb[2] == 0.86f, "default core_rgb");
    CHECK(c.inner_rgb[0] == 1.0f && c.inner_rgb[1] == 0.84f && c.inner_rgb[2] == 0.56f, "default inner_rgb");
    CHECK(c.outer_rgb[0] == 1.0f && c.outer_rgb[1] == 0.78f && c.outer_rgb[2] == 0.45f, "default outer_rgb");
    CHECK(c.inner_sigma_mult == 3.2f && c.outer_sigma_mult == 10.0f, "default sigma mults");
    CHECK(c.inner_weight == 0.55f && c.outer_weight == 0.14f, "default layer weights");
    CHECK(c.thickness_front_ratio == 1.08f && c.thickness_back_ratio == 0.92f, "default thickness ratios");
    CHECK(c.bounce_strength == 0.08f, "default bounce_strength");
    CHECK(c.bounce_rgb[0] == 1.0f && c.bounce_rgb[1] == 0.92f && c.bounce_rgb[2] == 0.74f, "default bounce_rgb");
    CHECK(c.intensity == 0.55f && c.hdr_knee == 1.6f && c.light_wrap == 0.08f, "default intensity/knee/wrap");
    CHECK(c.depth_margin == 0.2f && c.halo_depth_tilt == 0.8f && c.head_depth == 0.0f, "default depth params");
    CHECK(c.has_head_depth == 0 && c.input_is_linear == 0, "default flags");
}

/* ================================================================== */
/* Section a: FP64 reference parity.                                   */
/* ================================================================== */

struct ParityCase {
    const char* name;
    int W, H;
    bool use_depth, use_occ;   /* whether the optional maps are supplied */
    float src_lo, src_hi;      /* RGB texture range (kept below the k_eff gate margin on purpose) */
    uint32_t pat_base;         /* NaN/Inf injection pattern base */
    float rx, ry, tilt_deg;    /* per-case ellipse geometry overrides */
};

static void make_rgb_texture(std::vector<float>& v, int W, int H, float lo, float hi, int seed) {
    v.resize((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = ((size_t)y * W + x) * 3;
            const float r1 = det_rand(x, y, seed), r2 = det_rand(x, y, seed + 7), r3 = det_rand(x, y, seed + 13);
            const float checker = (((x >> 3) + (y >> 3)) & 1) ? 0.12f : -0.12f;
            v[i + 0] = lo + (hi - lo) * ref_clamp01_d(r1 + checker);
            v[i + 1] = lo + (hi - lo) * ref_clamp01_d(0.5f * (r1 + r2) - checker);
            v[i + 2] = lo + (hi - lo) * ref_clamp01_d(0.5f * (r2 + r3) + 0.5f * checker);
        }
    }
}

static void run_parity_case(cudaStream_t s, const ParityCase& pc) {
    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = pc.rx; cfg.ry = pc.ry; cfg.tilt_deg = pc.tilt_deg;
    cfg.cx = (float)(pc.W / 2);                 /* exact integer center: exercises the origin guard */
    cfg.cy = (float)(pc.H / 2);

    std::vector<float> h_src, h_depth, h_occ;
    make_rgb_texture(h_src, pc.W, pc.H, pc.src_lo, pc.src_hi, 11);
    inject_patterns(h_src, pc.pat_base);        /* sanitize-to-0 path inside the ROI */
    if (pc.use_depth) {
        h_depth.resize((size_t)pc.W * pc.H);
        for (int y = 0; y < pc.H; ++y)
            for (int x = 0; x < pc.W; ++x)
                h_depth[(size_t)y * pc.W + x] = det_rand(x, y, 23) * 3.0f;   /* [0,3) finite scene depths */
        inject_patterns(h_depth, pc.pat_base ^ 0x5A5A5A5Au);                 /* Inf/NaN depth samples */
        cfg.has_head_depth = 1;
    } else {
        cfg.has_head_depth = 0;
    }
    if (pc.use_occ) {
        h_occ.resize((size_t)pc.W * pc.H);
        for (int y = 0; y < pc.H; ++y)
            for (int x = 0; x < pc.W; ++x)
                h_occ[(size_t)y * pc.W + x] = det_rand(x, y, 31);            /* [0,1) feathered occluder */
        inject_patterns(h_occ, pc.pat_base ^ 0xA5A5A5A5u);                   /* NaN occluder samples */
    }

    const size_t n_rgb = (size_t)pc.W * pc.H * 3;
    const size_t n_hw = (size_t)pc.W * pc.H;
    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dst = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_depth = pc.use_depth ? dev_alloc_bytes(n_hw * sizeof(float)) : nullptr;
    float* d_occ = pc.use_occ ? dev_alloc_bytes(n_hw * sizeof(float)) : nullptr;
    if (!d_src || !d_dst || (pc.use_depth && !d_depth) || (pc.use_occ && !d_occ)) {
        CHECK(false, "parity cudaMalloc"); return;
    }
    upload_f32(d_src, h_src);                                    /* rule: cudaMemcpy + sizeof(T) */
    if (pc.use_depth) upload_f32(d_depth, h_depth);
    if (pc.use_occ) upload_f32(d_occ, h_occ);

    const int32_t rc = fdit_halo_3d_render_rgb_f32(d_src, d_dst, d_depth, d_occ, pc.W, pc.H, &cfg, s);
    CHECK(rc == 0, pc.name);
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "parity stream sync");

    std::vector<float> h_dst;
    download_f32(h_dst, d_dst, n_rgb);                           /* rule: x sizeof(T) */

    /* ROI mirror + per-pixel comparison. */
    int x0, x1, y0, y1;
    ref_roi(cfg, pc.W, pc.H, x0, x1, y0, y1);
    CHECK(x1 > x0 && y1 > y0, "parity ROI non-empty");

    RefCtx R;
    ref_make_ctx(R, &cfg, h_src.data(), pc.use_depth ? h_depth.data() : nullptr,
                 pc.use_occ ? h_occ.data() : nullptr, pc.W);

    double max_err = 0.0;
    size_t worst_i = 0;
    bool roi_finite_ok = true;
    for (int gy = y0; gy < y1; ++gy) {
        for (int gx = x0; gx < x1; ++gx) {
            const size_t i = ((size_t)gy * pc.W + gx) * 3;
            double er, eg_, eb;
            ref_render_pixel(R, gx, gy, er, eg_, eb);
            const double e[3] = { fabs((double)h_dst[i + 0] - er),
                                  fabs((double)h_dst[i + 1] - eg_),
                                  fabs((double)h_dst[i + 2] - eb) };
            for (int ch = 0; ch < 3; ++ch) {
                if (e[ch] > max_err) { max_err = e[ch]; worst_i = i + ch; }
            }
            if (!std::isfinite(h_dst[i]) || !std::isfinite(h_dst[i + 1]) || !std::isfinite(h_dst[i + 2]) ||
                f32_is_nan_bits(h_dst[i]) || f32_is_nan_bits(h_dst[i + 1]) || f32_is_nan_bits(h_dst[i + 2])) {
                roi_finite_ok = false;                            /* in-ROI outputs are sanitized+clamped */
            }
        }
    }
    CHECK(roi_finite_ok, "parity in-ROI outputs all finite (std::isnan + uint32 bit scan)");
    if (max_err > 2e-3) {
        std::printf("FAIL: %s parity max_err=%.3e at pixel float#%zu\n", pc.name, max_err, worst_i);
        ++g_fail;
    } else { ++g_pass; }

    /* Outside the ROI every float must be 0-ULP bit-exact against the source (copy path). */
    size_t mismatches = 0;
    for (int gy = 0; gy < pc.H; ++gy) {
        for (int gx = 0; gx < pc.W; ++gx) {
            if (gy >= y0 && gy < y1 && gx >= x0 && gx < x1) continue;
            const size_t i = ((size_t)gy * pc.W + gx) * 3;
            uint32_t a[3], b[3];
            std::memcpy(a, &h_dst[i], sizeof(a));                 /* NaN payloads included */
            std::memcpy(b, &h_src[i], sizeof(b));
            for (int ch = 0; ch < 3; ++ch) if (a[ch] != b[ch]) ++mismatches;
        }
    }
    CHECK(mismatches == 0, "parity out-of-ROI 0-ULP bit-exact vs source");

    cudaFree(d_src); cudaFree(d_dst);
    if (d_depth) cudaFree(d_depth);
    if (d_occ) cudaFree(d_occ);
}

static void test_parity(cudaStream_t s) {
    ParityCase cases[4] = {
        /* name                                            W    H   depth occ   lo    hi    pattern     rx     ry   tilt */
        { "parity A: sRGB tilted rx=120 ry=28 tilt=23 + depth/occ", 385, 257, true,  true,  0.10f, 0.88f, 0x7FC0FFEEu, 120.0f, 28.0f, 23.0f },
        { "parity B: linear rx=120 ry=28 tilt=23 no maps",          257, 193, false, false, 0.05f, 0.80f, 0x7FC0FFEFu, 120.0f, 28.0f, 23.0f },
        { "parity C: high-eccentricity rx=200 ry=6 tilt=-37 anchor repair", 513, 385, true, false, 0.10f, 0.88f, 0x7FC0FFF0u, 200.0f, 6.0f, -37.0f },
        { "parity D: stress rx=340 ry=5 tilt=67 linear occ-only",   385, 289, false, true,  0.05f, 0.80f, 0x7FC0FFF1u, 340.0f, 5.0f, 67.0f },
    };
    for (auto& pc : cases) run_parity_case(s, pc);
}

/* ================================================================== */
/* Section b: bit-exact identity outside ROI & intensity==0 contract.   */
/* ================================================================== */

static void test_identity(cudaStream_t s) {
    /* Larger canvas: with the default config (outer_sigma = 10*core_sigma = 60 -> half =
     * max(rx,ry) + 4*outer_sigma = 248 around center (320,256)) the ROI [72,569)x[8,505)
     * is a strict subset of [0,640)x[0,512). */
    const int W = 640, H = 512;
    const size_t n_rgb = (size_t)W * H * 3;
    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = cfg.ry = 8.0f;                       /* small tight ROI inside the image */
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);

    std::vector<float> h_src(n_rgb);
    for (size_t i = 0; i < n_rgb; ++i)
        h_src[i] = det_rand((int)i % W, (int)i / W, 5);

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dst = dev_alloc_bytes(n_rgb * sizeof(float));
    if (!d_src || !d_dst) { CHECK(false, "identity cudaMalloc"); return; }
    upload_f32(d_src, h_src);

    /* Out-of-place normal render: outside ROI must be bitwise identical to src (incl NaN payloads). */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &cfg, s) == 0,
          "identity out-of-place render rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity sync");
    std::vector<float> h_out;
    download_f32(h_out, d_dst, n_rgb);
    int x0, x1, y0, y1;
    ref_roi(cfg, W, H, x0, x1, y0, y1);
    CHECK(x1 > x0 && y1 > y0 && x1 - x0 < W && y1 - y0 < H,
          "identity ROI is a strict subset of the image");
    size_t mism = 0;
    for (int gy = 0; gy < H; ++gy)
        for (int gx = 0; gx < W; ++gx)
            if (!(gy >= y0 && gy < y1 && gx >= x0 && gx < x1)) {
                const size_t i = ((size_t)gy * W + gx) * 3;
                uint32_t a[3], b[3];
                std::memcpy(a, &h_out[i], sizeof(a));
                std::memcpy(b, &h_src[i], sizeof(b));
                for (int ch = 0; ch < 3; ++ch) if (a[ch] != b[ch]) ++mism;
            }
    CHECK(mism == 0, "identity out-of-place out-of-ROI 0-ULP bit-exact");

    /* Emission really lands inside the ROI (bitwise diff vs pristine source on >=1 pixel). */
    size_t roi_diff = 0;
    for (int gy = y0; gy < y1; ++gy)
        for (int gx = x0; gx < x1; ++gx) {
            const size_t i = ((size_t)gy * W + gx) * 3;
            uint32_t a[3], b[3];
            std::memcpy(a, &h_out[i], sizeof(a));
            std::memcpy(b, &h_src[i], sizeof(b));
            for (int ch = 0; ch < 3; ++ch) if (a[ch] != b[ch]) { ++roi_diff; break; }
        }
    CHECK(roi_diff > 0, "identity in-ROI pixels actually rendered (emission applied)");

    /* In-place exact aliasing on a PRISTINE re-uploaded source: the in-place result must be
     * bitwise identical to the out-of-place render (in-place == out-of-place). */
    upload_f32(d_src, h_src);                     /* re-upload: pristine source again */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_src, nullptr, nullptr, W, H, &cfg, s) == 0,
          "identity in-place exact aliasing allowed rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity in-place sync");
    std::vector<float> h_after;
    download_f32(h_after, d_src, n_rgb);
    CHECK(buf_bit_equal(h_after, h_out),
          "identity in-place render bitwise-equal to out-of-place render");

    /* intensity==0 out-of-place: bitwise src->dst copy path. Re-upload first so the copy source
     * is guaranteed pristine regardless of earlier in-place activity. */
    upload_f32(d_src, h_src);
    FditHalo3DConfig z = cfg;
    z.intensity = 0.0f;
    CHECK(cudaMemset(d_dst, 0xFF, n_rgb * sizeof(float)) == cudaSuccess,
          "identity poison dst with NaN bit pattern before intensity-0 test");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &z, s) == 0,
          "identity intensity==0 out-of-place rc==0 (bitwise copy path)");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity intensity-0 sync");
    std::vector<float> h_z;
    download_f32(h_z, d_dst, n_rgb);
    CHECK(buf_bit_equal(h_z, h_src),
          "identity intensity==0 out-of-place bitwise src->dst copy exact (NaN payloads preserved)");

    /* Empty ROI: re-upload first (pristine copy source), then out-of-place bitwise copy and the
     * in-place immediate-return-touches-zero-pixels contract with poison retained. */
    upload_f32(d_src, h_src);
    FditHalo3DConfig far_cfg = cfg;
    far_cfg.cx = -1.0e6f;                                   /* ROI completely off-image */
    CHECK(cudaMemset(d_dst, 0x7F, n_rgb * sizeof(float)) == cudaSuccess,
          "identity poison dst before empty-ROI test");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &far_cfg, s) == 0,
          "identity empty-ROI out-of-place rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity empty-ROI sync");
    download_f32(h_z, d_dst, n_rgb);
    CHECK(buf_bit_equal(h_z, h_src),
          "identity empty-ROI out-of-place still delivers bitwise src->dst copy");
    /* Re-poison dst with the NaN bit pattern: 0xFF -> 0xFFFFFFFF IS NaN, while 0x7F -> 0x7F7F7F7F
     * is a FINITE denormal and would fail the std::isnan assertion below. The out-of-place copy
     * above legitimately overwrote the first poison with the bitwise src copy; the zero-touch
     * contract must be re-checked against a fresh poison -- rendered IN-PLACE on d_dst itself so
     * any stray write into dst would clobber the poison and be caught. */
    CHECK(cudaMemset(d_dst, 0xFF, n_rgb * sizeof(float)) == cudaSuccess,
          "identity re-poison dst with NaN pattern before empty-ROI in-place zero-touch check");
    CHECK(fdit_halo_3d_render_rgb_f32(d_dst, d_dst, nullptr, nullptr, W, H, &far_cfg, s) == 0,
          "identity empty-ROI in-place rc==0 touches ZERO pixels");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "identity empty-ROI sync");
    download_f32(h_z, d_dst, n_rgb);
    bool all_nan = true;
    for (size_t i = 0; i < n_rgb; ++i) {
        uint32_t bits;                                                  /* rule: NaN bits via uint32_t */
        std::memcpy(&bits, &h_z[i], sizeof(bits));
        const bool nan_bits = ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
        if (!std::isnan(h_z[i]) || !nan_bits) { all_nan = false; break; }   /* rule: std::isnan */
    }
    CHECK(all_nan, "identity empty ROI touches ZERO pixels (NaN poison retained)");

    cudaFree(d_src); cudaFree(d_dst);
}

/* ================================================================== */
/* Section c: physics invariants (depth occlusion / wrap cap / shoulder). */
/* ================================================================== */

static void test_physics(cudaStream_t s) {
    const int W = 192, H = 160;
    const size_t n_rgb = (size_t)W * H * 3;
    const size_t n_hw = (size_t)W * H;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = 48.0f; cfg.ry = 16.0f; cfg.input_is_linear = 1;
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);

    std::vector<float> h_src(n_rgb), h_depth(n_hw), h_occ(n_hw);
    for (size_t i = 0; i < n_rgb; ++i)
        h_src[i] = 0.4f + 0.1f * det_rand((int)i % W, (int)i / W, 9);

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_a = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_b = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_depth = dev_alloc_bytes(n_hw * sizeof(float));
    float* d_occ = dev_alloc_bytes(n_hw * sizeof(float));
    if (!d_src || !d_a || !d_b || !d_depth || !d_occ) { CHECK(false, "physics cudaMalloc"); return; }
    upload_f32(d_src, h_src);

    /* --- depth occlusion: front arc visible, back arc attenuated --- */
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            h_depth[(size_t)y * W + x] = 0.5f;              /* uniform scene depth */
    upload_f32(d_depth, h_depth);

    FditHalo3DConfig noclip = cfg;
    noclip.has_head_depth = 0;
    FditHalo3DConfig clip = cfg;
    clip.has_head_depth = 1;
    clip.head_depth = 0.0f;
    clip.halo_depth_tilt = 4.0f;                            /* z_halo spans [-4, +4] over theta */

    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_a, d_depth, nullptr, W, H, &noclip, s) == 0,
          "physics no-depth render rc==0");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_b, d_depth, nullptr, W, H, &clip, s) == 0,
          "physics depth render rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "physics sync A/B");

    std::vector<float> h_a, h_b;
    download_f32(h_a, d_a, n_rgb);
    download_f32(h_b, d_b, n_rgb);

    /* Sample pixels on the top vs bottom of the ellipse: sin(theta) sign flips the halo depth,
     * so the occluded back arc must never exceed the visible front arc's brightening. */
    double front_delta_max = -1e30, back_delta_min = 1e30;
    int sampled_front = 0, sampled_back = 0;
    for (int gy = (int)cfg.cy - (int)cfg.ry - 4; gy <= (int)cfg.cy + (int)cfg.ry + 4; ++gy) {
        for (int gx = (int)cfg.cx - (int)cfg.rx - 4; gx <= (int)cfg.cx + (int)cfg.rx + 4; ++gx) {
            if (gx < 0 || gy < 0 || gx >= W || gy >= H) continue;
            const size_t i = ((size_t)gy * W + gx) * 3;
            const double da = (double)h_a[i] - (double)h_src[i];      /* unoccluded brightening */
            const double db = (double)h_b[i] - (double)h_src[i];      /* depth-occluded brightening */
            const bool top = ((double)gy < cfg.cy - cfg.ry * 0.5);    /* sin(theta) < 0 side */
            const bool bot = ((double)gy > cfg.cy + cfg.ry * 0.5);    /* sin(theta) > 0 side */
            if (da > 1e-6 && top) { front_delta_max = fmax(front_delta_max, da); ++sampled_front; }
            if (da > 1e-6 && bot) { back_delta_min = fmin(back_delta_min, db); ++sampled_back; }
        }
    }
    CHECK(sampled_front > 8 && sampled_back > 8,
          "physics sampled enough front/back arc pixels");
    CHECK(back_delta_min <= front_delta_max + 1e-6,
          "physics depth occlusion attenuates the veiled back arc vs the visible front arc");

    /* --- light_wrap cap: lw=0.5 must be bit-identical to lw=0.08 when an occ map is present --- */
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            h_occ[(size_t)y * W + x] = det_rand(x, y, 17) * 0.9f;
    upload_f32(d_occ, h_occ);

    FditHalo3DConfig w_lo = cfg, w_hi = cfg;
    w_lo.light_wrap = 0.08f; w_hi.light_wrap = 0.5f;         /* both clamp to the documented cap */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_a, nullptr, d_occ, W, H, &w_lo, s) == 0,
          "physics wrap=0.08 render rc==0");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_b, nullptr, d_occ, W, H, &w_hi, s) == 0,
          "physics wrap=0.5 render rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "physics wrap sync");
    download_f32(h_a, d_a, n_rgb);
    download_f32(h_b, d_b, n_rgb);
    CHECK(buf_bit_equal(h_a, h_b),
          "light_wrap capped at 0.08: lw=0.5 bit-identical to lw=0.08");

    /* --- sub-white shoulder: intensity=10 keeps every linear channel < 0.995 --- */
    FditHalo3DConfig hot = cfg;
    hot.intensity = 10.0f;
    std::vector<float> h_hot(n_rgb);
    for (size_t i = 0; i < n_rgb; ++i) h_hot[i] = 0.95f;     /* near-white base under a huge halo */
    upload_f32(d_src, h_hot);
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_a, nullptr, nullptr, W, H, &hot, s) == 0,
          "physics intensity=10 render rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "physics hot sync");
    download_f32(h_a, d_a, n_rgb);
    double max_out = 0.0;
    for (size_t i = 0; i < n_rgb; ++i) max_out = fmax(max_out, (double)h_a[i]);
    CHECK(max_out < 0.995 && scan_all_finite(h_a.data(), n_rgb),
          "gated C1 soft shoulder keeps every channel < 0.995 even at intensity=10");

    cudaFree(d_src); cudaFree(d_a); cudaFree(d_b); cudaFree(d_depth); cudaFree(d_occ);
}

/* ================================================================== */
/* Section d: fail-closed guards.                                       */
/* ================================================================== */

static void test_fail_closed(cudaStream_t s) {
    const int W = 32, H = 32;
    const size_t n_rgb = (size_t)W * H * 3;
    const size_t n_hw = (size_t)W * H;

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_dst = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_depth = dev_alloc_bytes(n_hw * sizeof(float));
    float* d_occ = dev_alloc_bytes(n_hw * sizeof(float));
    if (!d_src || !d_dst || !d_depth || !d_occ) { CHECK(false, "fail-closed cudaMalloc"); return; }

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);

    /* NULL required pointers -> -1. */
    CHECK(fdit_halo_3d_render_rgb_f32(nullptr, d_dst, nullptr, nullptr, W, H, &cfg, s) == -1,
          "guard: NULL src -> -1");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, nullptr, nullptr, nullptr, W, H, &cfg, s) == -1,
          "guard: NULL dst -> -1");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, nullptr, s) == -1,
          "guard: NULL cfg -> -1");

    /* Bad dims -> -2. */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, 0, H, &cfg, s) == -2,
          "guard: width<=0 -> -2");
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, -7, &cfg, s) == -2,
          "guard: height<=0 -> -2");

    /* Non-finite / out-of-range cfg fields -> -2. */
    {
        FditHalo3DConfig m = cfg; m.rx = 0.0f;
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s) == -2,
              "guard: rx<=0 -> -2");
        m = cfg; m.core_sigma = std::numeric_limits<float>::quiet_NaN();
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s) == -2,
              "guard: non-finite core_sigma -> -2");
        m = cfg; m.light_wrap = 1.5f;
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s) == -2,
              "guard: light_wrap>1 -> -2");
        m = cfg; m.has_head_depth = 2;
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s) == -2,
              "guard: has_head_depth not in {0,1} -> -2");
        m = cfg; m.input_is_linear = -1;
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s) == -2,
              "guard: input_is_linear not in {0,1} -> -2");
        m = cfg; m.intensity = -0.5f;
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s) == -2,
              "guard: intensity<0 -> -2");
        m = cfg; m.thickness_back_ratio = 0.0f;
        CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_dst, nullptr, nullptr, W, H, &m, s) == -2,
              "guard: thickness ratio<=0 -> -2");
    }

    /* Misalignment -> -2 (offset pointers are still valid cudaMalloc'd memory). */
    void* raw = nullptr;
    CHECK(cudaMalloc(&raw, n_rgb * sizeof(float) + 64u) == cudaSuccess && raw,
          "guard: extra cudaMalloc for misaligned pointers");
    float* off1 = reinterpret_cast<float*>(reinterpret_cast<char*>(raw) + 1);
    CHECK(fdit_halo_3d_render_rgb_f32(off1, d_dst, nullptr, nullptr, W, H, &cfg, s) == -2,
          "guard: misaligned src (+1 byte) -> -2");
    float* off5 = reinterpret_cast<float*>(reinterpret_cast<char*>(raw) + 5);
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, off5, nullptr, nullptr, W, H, &cfg, s) == -2,
          "guard: misaligned dst (+5 bytes) -> -2");
    cudaFree(raw);

    /* Partial overlap (distinct pointers whose ranges intersect) -> -2. Shift src by one full
     * RGB pixel (+3 floats): ranges still intersect but the pointers differ (never an exact
     * alias). NOTE: `1u / sizeof(float)` would integer-divide to 0 and degenerate into exact
     * in-place aliasing -- use plain float-pointer arithmetic. */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src + 3, d_src,
                                      nullptr, nullptr, W - 3, H, &cfg, s) == -2,
          "guard: partial overlap shifted src/dst pair -> -2");

    /* Cross-size aliasing: dst pointing at the 1-channel depth buffer WHILE that same pointer is
     * also passed as the depth argument -> the dst/depth ranges overlap with different channel
     * counts (sz_rgb vs sz_hw), which is not an exact src/dst alias -> -2. */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_depth, d_depth, nullptr, W, H, &cfg, s) == -2,
          "guard: dst aliases 1ch depth buffer (cross-size alias) -> -2");

    /* Exact in-place full aliasing with equal sizes is allowed. */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_src, nullptr, nullptr, W, H, &cfg, s) == 0,
          "guard: exact in-place dst==src allowed rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess,
          "guard sync after valid in-place render");

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_depth); cudaFree(d_occ);
}

/* ================================================================== */
/* Section e: CUDA Graph capture/replay + 0 B VRAM leak.                */
/* ================================================================== */

static void test_graph_vram(cudaStream_t s) {
    const int W = 96, H = 72;
    const size_t n_rgb = (size_t)W * H * 3;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = 20.0f; cfg.ry = 9.0f; cfg.tilt_deg = 15.0f;
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);

    std::vector<float> h_src(n_rgb);
    for (size_t i = 0; i < n_rgb; ++i)
        h_src[i] = det_rand((int)i % W, (int)i / W, 3);

    float* d_src = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_ref = dev_alloc_bytes(n_rgb * sizeof(float));
    float* d_out = dev_alloc_bytes(n_rgb * sizeof(float));
    if (!d_src || !d_ref || !d_out) { CHECK(false, "graph cudaMalloc"); return; }
    upload_f32(d_src, h_src);

    /* Warm up once before any cudaMemGetInfo delta assertion (hygiene rule #4). */
    CHECK(fdit_halo_3d_render_rgb_f32(d_src, d_ref, nullptr, nullptr, W, H, &cfg, s) == 0,
          "graph warm-up reference render rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "graph warm-up sync");

    /* Poison the output buffer with an all-ones NaN bit pattern before capture (rule #3). */
    CHECK(cudaMemset(d_out, 0xFF, n_rgb * sizeof(float)) == cudaSuccess,
          "graph poison device output with NaN bit pattern before capture");

    cudaGraph_t graph = nullptr;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess,
          "graph begin stream capture");
    const int32_t rc_cap = fdit_halo_3d_render_rgb_f32(d_src, d_out, nullptr, nullptr, W, H, &cfg, s);
    CHECK(rc_cap == 0, "graph: render inside capture returns rc==0 (capture-safe API)");
    CHECK(cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr,
          "graph end capture -> graph object");

    cudaGraphExec_t exec = nullptr;
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess,
          "graph instantiate exec");

    /* One warm-up launch+sync before measuring VRAM (rule #4). */
    CHECK(cudaGraphLaunch(exec, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess,
          "graph warm-up launch succeeds");
    const size_t used0 = gpu_used_bytes();

    bool replay_ok = true;
    for (int i = 0; i < 3; ++i)
        if (cudaGraphLaunch(exec, s) != cudaSuccess) replay_ok = false;
    CHECK(replay_ok && cudaStreamSynchronize(s) == cudaSuccess,
          "3 graph replays succeed after warm-up cycle");

    const size_t used1 = gpu_used_bytes();
    CHECK(used1 == used0,
          "0 B VRAM leak across warm-up + 3 repeated cycles (cudaMemGetInfo delta == 0)");

    /* Replay result must be bit-exact against the non-graph reference render. */
    std::vector<float> h_replay, h_ref;
    download_f32(h_replay, d_out, n_rgb);
    download_f32(h_ref, d_ref, n_rgb);
    CHECK(buf_bit_equal(h_replay, h_ref),
          "CUDA Graph capture/replay bit-exact parity vs direct render (poison fully overwritten)");

    if (graph) (void)cudaGraphDestroy(graph);
    if (exec) (void)cudaGraphExecDestroy(exec);
    cudaFree(d_src); cudaFree(d_ref); cudaFree(d_out);
}

/* ================================================================== */
/* Section f: 26 MP warm in-place benchmark (< 5.0 ms).                 */
/* ================================================================== */

static void test_bench_26mp(cudaStream_t s) {
    const int W = 6240, H = 4160;
    const size_t n_rgb = (size_t)W * H * 3;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.rx = 360.0f; cfg.ry = 110.0f; cfg.core_sigma = 12.0f;
    cfg.cx = (float)(W / 2); cfg.cy = (float)(H / 2);

    std::vector<float> h_src(n_rgb);
    for (size_t i = 0; i < n_rgb; ++i)
        h_src[i] = det_rand((int)(i % (size_t)W), (int)(i / (size_t)W), 41);

    float* d_img = dev_alloc_bytes(n_rgb * sizeof(float));
    if (!d_img) { CHECK(false, "bench cudaMalloc 26MP"); return; }
    upload_f32(d_img, h_src);

    /* Warm up once so clocks and caches are hot before timing (rule #4). */
    CHECK(fdit_halo_3d_render_rgb_f32(d_img, d_img, nullptr, nullptr, W, H, &cfg, s) == 0,
          "bench warm-up in-place render rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "bench warm-up sync");

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    CHECK(cudaEventCreate(&t0) == cudaSuccess && cudaEventCreate(&t1) == cudaSuccess,
          "bench events create");

    const int reps = 3;
    float total_ms = 0.0f;
    for (int r = 0; r < reps; ++r) {
        CHECK(cudaEventRecord(t0, s) == cudaSuccess, "bench event record start");
        CHECK(fdit_halo_3d_render_rgb_f32(d_img, d_img, nullptr, nullptr, W, H, &cfg, s) == 0,
              "bench timed in-place render rc==0");
        CHECK(cudaEventRecord(t1, s) == cudaSuccess, "bench event record stop");
        CHECK(cudaEventSynchronize(t1) == cudaSuccess, "bench event sync");
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess, "bench elapsed time");
        total_ms += ms;
    }
    const float avg_ms = total_ms / (float)reps;
    std::printf("bench halo_3d 26MP %.3f ms per rep\n", avg_ms);
    CHECK(avg_ms < 5.0f, "26MP warm in-place halo render under 5.0 ms");

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_img);
}

/* ================================================================== */
/* Section g (Wave FD-W19h): cranial-axis solver — ABI + fail-closed codes.
 * CPU-only: every check below returns before any CUDA call is made.       */
/* ================================================================== */

static void test_cranial_errors_and_abi() {
    CHECK(sizeof(FditHaloCranialPose) == 80, "FditHaloCranialPose sizeof == 80");
    CHECK(alignof(FditHaloCranialPose) == 4, "FditHaloCranialPose alignof == 4");

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);

    FditHaloCranialPose good;
    std::memset(&good, 0, sizeof(good));
    good.forehead_x = 331.0f; good.forehead_y = 215.0f;
    good.chin_x = 256.0f;     good.chin_y = 400.0f;

    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, nullptr, &cfg, nullptr) == -1,
          "NULL pose -> -1");
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &good, nullptr, nullptr) == -1,
          "NULL inout_cfg -> -1");
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 0, 512, &good, &cfg, nullptr) == -2,
          "width <= 0 -> -2");
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, -3, &good, &cfg, nullptr) == -2,
          "height <= 0 -> -2");

    FditHaloCranialPose bad;
    bad = good; bad.has_rot_matrix = 7;
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &bad, &cfg, nullptr) == -2,
          "has_rot_matrix not in {0,1} -> -2");
    bad = good; bad.reserved1 = 5;
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &bad, &cfg, nullptr) == -2,
          "nonzero reserved -> -2");
    bad = good; bad.forehead_x = std::numeric_limits<float>::quiet_NaN();
    CHECK(std::isnan(bad.forehead_x), "test NaN construction via quiet_NaN");
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &bad, &cfg, nullptr) == -2,
          "non-finite landmark -> -2");
    bad = good; bad.gap_ratio = std::numeric_limits<float>::infinity();
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &bad, &cfg, nullptr) == -2,
          "non-finite tunable -> -2");
    bad = good; bad.has_rot_matrix = 1;
    bad.rot_col1[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &bad, &cfg, nullptr) == -2,
          "non-finite rot column -> -2");
    bad = good; bad.chin_x = bad.forehead_x + 1.0f; bad.chin_y = bad.forehead_y;
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &bad, &cfg, nullptr) == -2,
          "H_face < 4 -> -2");

    /* misaligned pose / cfg pointers -> -2 (first non-4-aligned offset of a stack buffer) */
    static unsigned char mis_buf[sizeof(FditHaloCranialPose) + 8];
    uintptr_t a_pose = reinterpret_cast<uintptr_t>(mis_buf);
    size_t off = 0; while (((a_pose + off) & 3u) == 0u) ++off;
    const FditHaloCranialPose* mis_pose = reinterpret_cast<const FditHaloCranialPose*>(a_pose + off);
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, mis_pose, &cfg, nullptr) == -2,
          "misaligned pose -> -2");
    static unsigned char mis_cfg[sizeof(FditHalo3DConfig) + 8];
    uintptr_t a_cfg = reinterpret_cast<uintptr_t>(mis_cfg);
    size_t coff = 0; while (((a_cfg + coff) & 3u) == 0u) ++coff;
    FditHalo3DConfig* mis_c = reinterpret_cast<FditHalo3DConfig*>(a_cfg + coff);
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &good, mis_c, nullptr) == -2,
          "misaligned inout_cfg -> -2");

    /* valid NULL-matte call: pure host math (no CUDA touched), rc==0 and sane geometry */
    FditHalo3DConfig cfg2;
    fdit_halo_3d_default_config(&cfg2);
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &good, &cfg2, nullptr) == 0,
          "valid NULL-matte solve rc==0 without any CUDA call");
    CHECK_NEAR(cfg2.tilt_deg, std::atan2(75.0, 185.0) * 180.0 / TEST_PI, 0.05,
               "NULL-matte tilt_deg == atan2(u.x,-u.y) deg convention");
    CHECK(cfg2.rx > 0.0f && cfg2.ry > 0.0f && cfg2.ry < cfg2.rx,
          "NULL-matte rx/ry positive with ry < rx");
}

/* ================================================================== */
/* Section h (Wave FD-W19h): cranial-axis solver — frontal right-tilted head
 * (+22.1 deg DSCF2485-style) with synthetic circular head alpha + overhead arm gap. */
/* ================================================================== */

static void test_cranial_frontal(cudaStream_t s) {
    const int W = 512, H = 512;
    const double theta = 22.1 * TEST_PI / 180.0;           /* head tilt right (clockwise) */
    const double Hf = 200.0;                               /* forehead-chin distance px */

    /* Landmarks: chin -> forehead along the tilted up-axis (image Y-down: up == (sin t, -cos t)). */
    const double chin_x = 256.0, chin_y = 400.0;
    const double fx = chin_x + Hf * std::sin(theta);
    const double fy = chin_y - Hf * std::cos(theta);

    /* Synthetic circular head: center 110 px below the forehead along -u so the axis ray crosses
     * the silhouette at exactly t_top = R - 110 = 40 px; plus an overhead arm bar separated by a
     * clean background gap (~145 px out along the axis ray) that must never hijack the crown. */
    const double R = 150.0;
    const double cx_c = fx - 110.0 * std::sin(theta);      /* C = F + 110*u_down = F - 110*u_up */
    const double cy_c = fy + 110.0 * std::cos(theta);

    std::vector<float> h_alpha((size_t)W * H, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double dx = (double)x + 0.5 - cx_c, dy = (double)y + 0.5 - cy_c;
            if (dx * dx + dy * dy <= R * R) h_alpha[(size_t)y * W + x] = 1.0f;                  /* head disk */
            if (y >= 40 && y < 80 && x >= 150 && x < 450) h_alpha[(size_t)y * W + x] = 1.0f;   /* overhead arm */
        }
    }

    float* d_alpha = dev_alloc_bytes((size_t)W * H * sizeof(float));
    if (!d_alpha) { CHECK(false, "cranial frontal cudaMalloc"); return; }
    upload_f32(d_alpha, h_alpha);                          /* rule: x sizeof(T), never host .data() to kernel */

    FditHaloCranialPose pose;
    std::memset(&pose, 0, sizeof(pose));
    pose.forehead_x = (float)fx; pose.forehead_y = (float)fy;
    pose.chin_x = (float)chin_x; pose.chin_y = (float)chin_y;
    pose.has_rot_matrix = 0;                               /* pure 2D axis path */

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    cfg.cx = -7.0f; cfg.cy = -9.0f; cfg.rx = 3.0f; cfg.ry = 2.0f; cfg.tilt_deg = 77.0f;  /* sentinels */

    CHECK(fdit_halo_3d_solve_cranial_axis_f32(d_alpha, W, H, &pose, &cfg, s) == 0,
          "cranial frontal solve rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "cranial frontal sync");

    /* Untouched-field preservation: every non-geometry field must equal the defaults bit-exactly. */
    FditHalo3DConfig ref_cfg;
    fdit_halo_3d_default_config(&ref_cfg);
    CHECK(cfg.core_sigma == ref_cfg.core_sigma && cfg.intensity == ref_cfg.intensity &&
          cfg.hdr_knee == ref_cfg.hdr_knee && cfg.light_wrap == ref_cfg.light_wrap &&
          cfg.depth_margin == ref_cfg.depth_margin && cfg.halo_depth_tilt == ref_cfg.halo_depth_tilt &&
          cfg.core_rgb[0] == ref_cfg.core_rgb[0] && cfg.outer_weight == ref_cfg.outer_weight &&
          cfg.thickness_back_ratio == ref_cfg.thickness_back_ratio &&
          cfg.bounce_strength == ref_cfg.bounce_strength,
          "cranial solver preserves all color/intensity/glow fields untouched");

    /* tilt_deg within 0.1 deg of +22.1 (u_up == normalize(forehead-chin) == (sin t, -cos t)). */
    const double tilt_expected = theta * 180.0 / TEST_PI;
    CHECK_NEAR(cfg.tilt_deg, tilt_expected, 0.1,
               "cranial frontal tilt_deg within 0.1 deg (+22.1 deg right lean)");

    /* rx/ry from documented defaults: rx = 0.5*1.44*H_face = 144; ry_ratio -> clamp(0.24+gain*|rz|) with rz=0 -> 0.24. */
    CHECK_NEAR(cfg.rx, 0.5 * 1.44 * Hf, 1e-3, "cranial frontal rx == 0.72*H_face default size_ratio");
    CHECK_NEAR(cfg.ry, cfg.rx * 0.24, 1e-3, "cranial frontal ry/rx == 0.24 base openness (no rot matrix)");

    /* Strict coaxiality of P_halo on u_up from P_origin == forehead (2D path). */
    const double ux = std::sin(theta), uy = -std::cos(theta);
    const double vx = cfg.cx - fx, vy = cfg.cy - fy;
    const double cross = vx * uy - vy * ux;
    const double alongv = vx * ux + vy * uy;
    CHECK(fabs(cross) <= 0.05, "P_halo strictly coaxial on u_up (cross ~ 0)");
    CHECK(alongv > 0.0, "P_halo lies on the crown side (+u_up) of P_origin");

    /* Crown ray stops at head top: implied t_crown = along - gap_eff*H_face with gap_eff default
     * 0.22; analytic silhouette crossing at t_top = R - 110 = 40 px (+/- discretization). The
     * overhead arm sits ~145 px out along the axis ray: anything >= 100 px means hijack. */
    const double t_implied = alongv - 0.22 * Hf;
    CHECK_NEAR(t_implied, R - 110.0, 6.0,
               "crown ray stops at head top (~40 px), NOT the overhead arm");
    CHECK(t_implied < 100.0, "overhead raised arm ignored (t_crown far below arm distance ~145 px)");

    cudaFree(d_alpha);
}

/* ================================================================== */
/* Section i (Wave FD-W19h): cranial-axis solver — 3/4 profile yaw=+36 pitch=-23
 * (DSCF2467-style). CPU-only: NULL matte exercises the deterministic host-side
 * default t_crown path and validates yaw-corrected P_origin + pitch-openness ry/rx. */
/* ================================================================== */

static void test_cranial_profile() {
    const double yaw = 36.0 * TEST_PI / 180.0, pitch = -23.0 * TEST_PI / 180.0;
    const double sy = std::sin(yaw), cyw = std::cos(yaw);
    const double sp = std::sin(pitch), cp = std::cos(pitch);

    FditHaloCranialPose pose;
    std::memset(&pose, 0, sizeof(pose));
    /* R = Ry(yaw)*Rx(pitch): col1 = R[:,1] up-axis, col2 = R[:,2] forward-axis (camera Y-up). */
    pose.rot_col1[0] = (float)(sy * sp);   pose.rot_col1[1] = (float)cp;   pose.rot_col1[2] = (float)(cyw * sp);
    pose.rot_col2[0] = (float)(sy * cp);   pose.rot_col2[1] = (float)(-sp); pose.rot_col2[2] = (float)(cyw * cp);
    pose.has_rot_matrix = 1;
    pose.pitch_openness_gain = 0.5f;                                /* exercises the foreshortening gain */

    const double Hf_nom = 220.0;
    const double lean = 7.0 * TEST_PI / 180.0;                      /* slight in-image head lean */
    pose.chin_x = (float)200.0; pose.chin_y = (float)380.0;
    pose.forehead_x = (float)(200.0 + Hf_nom * std::sin(lean));
    pose.forehead_y = (float)(380.0 - Hf_nom * std::cos(lean));

    /* Independent FP64 reference mirroring the documented contract exactly (uses the float-rounded
     * landmarks/tunables the API actually sees). */
    const double frx = pose.forehead_x, fry = pose.forehead_y;
    const double chx = pose.chin_x, chy = pose.chin_y;
    const double Hf_ref = std::hypot(frx - chx, fry - chy);
    CHECK(Hf_ref >= 4.0, "profile reference H_face >= 4");
    const double u2x = (frx - chx) / Hf_ref, u2y = (fry - chy) / Hf_ref;
    const double r1x = pose.rot_col1[0], r1y = -(double)pose.rot_col1[1];
    const double n3 = std::hypot(r1x, r1y);
    CHECK(n3 > 1e-4, "profile rot_col1 usable in image plane");
    double u3x = r1x / n3, u3y = r1y / n3;
    if (u3x * u2x + u3y * u2y < 0.0) { u3x = -u3x; u3y = -u3y; }
    double umx = 0.60 * u3x + 0.40 * u2x, umy = 0.60 * u3y + 0.40 * u2y;
    const double mn = std::hypot(umx, umy);
    umx /= mn; umy /= mn;
    const double orgx = frx - 0.22 * Hf_ref * pose.rot_col2[0];
    const double oily = fry - 0.22 * Hf_ref * (-(double)pose.rot_col2[1]);
    const double gap_eff = 0.22;                                    /* <= 0 -> documented default */
    const double t_crown_ref = 0.35 * Hf_ref;                       /* NULL matte default */
    const double d_ref = t_crown_ref + gap_eff * Hf_ref;
    const double phx_ref = orgx + d_ref * umx, phy_ref = oily + d_ref * umy;
    const double tilt_ref = std::atan2(umx, -umy) * 180.0 / TEST_PI;
    const double rx_ref = 0.5 * 1.44 * Hf_ref;
    double rr = 0.24 + 0.5 * std::fabs((double)pose.rot_col1[2]);
    rr = fmin(fmax(rr, 0.24), 0.44);
    const double ry_ref = rx_ref * rr;

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(nullptr, 512, 512, &pose, &cfg, nullptr) == 0,
          "cranial profile solve rc==0 (NULL matte, no CUDA)");

    CHECK_NEAR(cfg.cx, phx_ref, 0.25, "profile P_halo.x matches FP64 yaw-fused reference");
    CHECK_NEAR(cfg.cy, phy_ref, 0.25, "profile P_halo.y matches FP64 yaw-fused reference");
    CHECK_NEAR(cfg.tilt_deg, tilt_ref, 0.1, "profile tilt_deg matches FP64 fused-axis reference");
    CHECK_NEAR(cfg.rx, rx_ref, 0.05, "profile rx == 0.72*H_face default size_ratio");
    CHECK_NEAR(cfg.ry, ry_ref, 0.05, "profile pitch-openness ry/rx == clamp(0.24+gain*|col1.z|)");

    /* Yaw skull-core offset: implied origin P_halo - d*u_up must sit ~32 px off the forehead
     * landmark along -(rot_col2[0], -rot_col2[1]) — proves the origin was corrected, not forehead. */
    const double org_ix = cfg.cx - d_ref * umx;
    const double org_iy = cfg.cy - d_ref * umy;
    CHECK_NEAR(org_ix, orgx, 0.25, "yaw-corrected P_origin.x matches reference");
    CHECK_NEAR(org_iy, oily, 0.25, "yaw-corrected P_origin.y matches reference");
    const double off_mag = std::hypot(org_ix - frx, org_iy - fry);
    CHECK(off_mag > 25.0 && off_mag < 40.0,
          "P_origin shifted off forehead by the yaw skull-core offset (~32 px)");
}

/* ================================================================== */
/* Section j (Wave FD-W19h): cranial-axis solver — 0 B VRAM leak over warm-up + 3 cycles. */
/* ================================================================== */

static void test_cranial_vram_leak(cudaStream_t s) {
    const int W = 256, H = 256;
    std::vector<float> h_alpha((size_t)W * H, 0.0f);
    for (int y = 64; y < 200; ++y)
        for (int x = 64; x < 200; ++x)
            h_alpha[(size_t)y * W + x] = 1.0f;

    float* d_alpha = dev_alloc_bytes((size_t)W * H * sizeof(float));
    if (!d_alpha) { CHECK(false, "cranial leak cudaMalloc"); return; }
    upload_f32(d_alpha, h_alpha);                          /* rule: x sizeof(T) */

    FditHaloCranialPose pose;
    std::memset(&pose, 0, sizeof(pose));
    pose.forehead_x = 130.0f; pose.forehead_y = 90.0f;
    pose.chin_x = 128.0f;     pose.chin_y = 290.0f;        /* H_face ~= 200 */

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);

    /* Warm up once before any cudaMemGetInfo delta assertion (rule #4): the first call lazily
     * allocates the persistent mutex-protected scratch buffer; later calls reuse it (0 B delta). */
    CHECK(fdit_halo_3d_solve_cranial_axis_f32(d_alpha, W, H, &pose, &cfg, s) == 0,
          "cranial leak warm-up rc==0");
    CHECK(cudaStreamSynchronize(s) == cudaSuccess, "cranial leak warm-up sync");

    const size_t used0 = gpu_used_bytes();
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
        if (fdit_halo_3d_solve_cranial_axis_f32(d_alpha, W, H, &pose, &cfg, s) != 0) ok = false;
    }
    CHECK(ok && cudaStreamSynchronize(s) == cudaSuccess,
          "3 cranial solves after warm-up succeed");
    const size_t used1 = gpu_used_bytes();
    CHECK(used1 == used0,
          "cranial-axis solver: 0 B VRAM leak across warm-up + 3 repeated cycles (persistent scratch)");

    cudaFree(d_alpha);
}

/* ================================================================== */
/* Section k (Wave FD-W19h): cranial-axis solver on a cudaStreamNonBlocking stream. */
/* ================================================================== */

static void test_cranial_nonblocking_stream(cudaStream_t nb) {
    const int W = 256, H = 256;
    std::vector<float> h_alpha((size_t)W * H, 0.0f);
    for (int y = 64; y < 200; ++y)
        for (int x = 64; x < 200; ++x)
            h_alpha[(size_t)y * W + x] = 1.0f;

    float* d_alpha = dev_alloc_bytes((size_t)W * H * sizeof(float));
    if (!d_alpha) { CHECK(false, "nonblocking-stream cudaMalloc"); return; }
    upload_f32(d_alpha, h_alpha);                          /* rule: x sizeof(T) */

    FditHaloCranialPose pose;
    std::memset(&pose, 0, sizeof(pose));
    pose.forehead_x = 130.0f; pose.forehead_y = 90.0f;
    pose.chin_x = 128.0f;     pose.chin_y = 290.0f;        /* H_face ~= 200 */

    FditHalo3DConfig cfg;
    fdit_halo_3d_default_config(&cfg);

    CHECK(fdit_halo_3d_solve_cranial_axis_f32(d_alpha, W, H, &pose, &cfg, nb) == 0,
          "cranial solve on cudaStreamNonBlocking rc==0");
    CHECK(cudaStreamSynchronize(nb) == cudaSuccess,
          "cranial solve non-blocking stream sync succeeds (no default-stream race)");
    CHECK(std::isfinite(cfg.cx) && std::isfinite(cfg.cy) && std::isfinite(cfg.tilt_deg),
          "non-blocking-stream solved geometry is finite");

    cudaFree(d_alpha);
}

/* ================================================================== */

int main() {
    std::printf("== fdit-w16a fused physical 3D-occluded angel-halo test suite ==\n");

    ref_build_table();
    test_default_config();                      /* CPU-only: runs even without a GPU */
    test_cranial_errors_and_abi();              /* Wave FD-W19h: CPU-only ABI/fail-closed checks */
    test_cranial_profile();                     /* Wave FD-W19h: CPU-only yaw/pitch parity check */

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess) dev_count = 0;
    if (dev_count > 0) {
        cudaStream_t stream = nullptr;
        CHECK(cudaStreamCreate(&stream) == cudaSuccess, "test stream create");
        test_parity(stream);
        test_identity(stream);
        test_physics(stream);
        test_fail_closed(stream);
        test_graph_vram(stream);
        test_bench_26mp(stream);
        test_cranial_frontal(stream);           /* Wave FD-W19h: frontal raycast geometry */
        test_cranial_vram_leak(stream);         /* Wave FD-W19h: 0 B VRAM leak over 3 cycles */
        cudaStream_t nb_stream = nullptr;
        CHECK(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking) == cudaSuccess,
              "non-blocking stream create");
        if (nb_stream) {
            test_cranial_nonblocking_stream(nb_stream);
            cudaStreamDestroy(nb_stream);
        }
        if (stream) cudaStreamDestroy(stream);
    } else {
        std::printf("SKIP GPU sections no CUDA device visible\n");
    }

    std::printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
