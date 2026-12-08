/*
 * Wave FD-W13b -- AutoLumNet (arXiv:2608.19860) Monotone Optimal Transport Tone Curve
 * + Bounded Local Residual unit tests. Covers: C ABI defaults + NULL/dim/cfg/alignment/
 * partial-overlap fail-closed guards (-1/-2); strict monotonicity (0 inversions across
 * 100k sorted luminance points for extreme logits -50..+50 in BOTH interp modes, with
 * exact zero-tolerance strictness on the knot table itself); exact CPU FP64 parity
 * (< 1e-4 max_abs) across color_mode {Rec.709, Oklab} x input_is_linear {sRGB, linear}
 * x residual/skin presence x interp {linear, PCHIP}, plus in-place == out-of-place
 * bit-exactness; CUDA-Graph capture/replay with NaN-poisoned outputs; 0 B VRAM leak
 * across 5 cycles after warmup; live 26MP (6240x4160) benchmark asserting warm
 * wall_ms < 5.0 on RTX 5060 Ti.
 *
 * CUDA test hygiene: every device call goes through cudaMalloc + cudaMemcpy
 * (never host .data() into kernels), every memcpy byte count is multiplied by
 * sizeof(T), output buffers are NaN-poisoned before each run and before graph
 * capture/replay (poison verified via uint32_t bit compare), std::isnan /
 * std::isfinite are used for NaN checks (never x != NAN), and cudaMemGetInfo
 * deltas are asserted == 0 across repeated cycles after a single warmup cycle.
 */

#include "fdit_optical_v4.h"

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

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s | ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

/* ---- deterministic RNG (xorshift32 -> U(-1,1)) ---- */
uint32_t g_lcg = 0x9e3779b9u;
float frand() {
    g_lcg ^= g_lcg << 13; g_lcg ^= g_lcg >> 17; g_lcg ^= g_lcg << 5;
    return (static_cast<double>(g_lcg >> 8) / 16777216.0) * 2.0 - 1.0;
}

/* ---- NaN-bit helpers (hygiene rule 5: std::isnan + uint32_t bit compare) ---- */
static float nan_poison() {
    uint32_t bits = 0x7FC0DEADu; /* quiet NaN payload */
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
static uint32_t float_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

static size_t query_used_vram() {
    (void)cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* ---- device buffer wrapper: cudaMalloc + cudaMemcpy H2D/D2H only ---- */
struct DevF32 {
    float* d = nullptr;
    size_t n = 0;

    bool upload(const std::vector<float>& h) {
        reset();
        n = h.size();
        if (n == 0) return true;
        if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) { d = nullptr; return false; }
        return cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    bool download(std::vector<float>& h) const {
        h.resize(n);
        if (n == 0) return true;
        return cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    void reset() { if (d) { cudaFree(d); d = nullptr; } n = 0; }
    ~DevF32() { reset(); }
    DevF32() = default;
    DevF32(const DevF32&) = delete;
    DevF32& operator=(const DevF32&) = delete;
};

/* Raw buffer with RAII free (used for the misalignment / partial-overlap guards). */
struct DevRaw {
    void* d = nullptr;
    size_t bytes = 0;
    bool alloc(size_t n) { reset(); bytes = n; if (n == 0) return true; return cudaMalloc(&d, n) == cudaSuccess; }
    void reset() { if (d) { cudaFree(d); d = nullptr; } bytes = 0; }
    ~DevRaw() { reset(); }
    DevRaw() = default;
    DevRaw(const DevRaw&) = delete;
    DevRaw& operator=(const DevRaw&) = delete;
};

/* ========================================================================== */
/* ---- CPU FP64 reference: exact mirror of the kernel per-pixel math     ---- */
/* ========================================================================== */

static double ref_clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }
static double ref_sanitize(double v) { return std::isfinite(v) ? ref_clamp01(v) : 0.0; }

static double ref_srgb_to_lin(double c) {
    if (c <= 0.0) return 0.0;
    if (c <= 0.04045) return c / 12.92;
    return std::pow((c + 0.055) / 1.055, 2.4);
}
static double ref_lin_to_srgb(double c) {
    if (c <= 0.0) return 0.0;
    if (c <= 0.0031308) return c * 12.92;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

static void ref_oklab_fwd(double r, double g, double b, double& L, double& A, double& B) {
    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double l_ = std::cbrt(l), m_ = std::cbrt(m), s_ = std::cbrt(s);
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
}
static void ref_oklab_inv(double L, double A, double B, double& r, double& g, double& b) {
    const double l_ = L + 0.3963377774 * A + 0.2158037573 * B;
    const double m_ = L - 0.1055613458 * A - 0.0638541728 * B;
    const double s_ = L - 0.0894841775 * A - 1.2914855480 * B;
    const double l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

/* Monotone tone curve T evaluated in FP64 from f32 knot values (same algorithm as
 * the kernel: piecewise-linear or Fritsch-Carlson-limited cubic Hermite). */
static double ref_T(const std::vector<double>& kv, int interp_mode, double y) {
    const int K = static_cast<int>(kv.size()) - 1;
    const double yk = y * static_cast<double>(K);
    int i = static_cast<int>(yk);
    if (i < 0) i = 0;
    if (i > K - 1) i = K - 1;
    const double t = yk - static_cast<double>(i);
    const double v0 = kv[static_cast<size_t>(i)];
    const double v1 = kv[static_cast<size_t>(i) + 1];
    if (interp_mode == 0) return v0 + t * (v1 - v0);
    const double inv_dx = static_cast<double>(K);
    std::vector<double> m(static_cast<size_t>(K) + 1, 0.0);
    for (int j = 0; j <= K; ++j) {
        if (j == 0) m[static_cast<size_t>(j)] = inv_dx * (kv[1] - kv[0]);
        else if (j == K) m[static_cast<size_t>(j)] = inv_dx * (kv[K] - kv[K - 1]);
        else {
            const double dl = inv_dx * (kv[static_cast<size_t>(j)] - kv[static_cast<size_t>(j) - 1]);
            const double dr = inv_dx * (kv[static_cast<size_t>(j) + 1] - kv[static_cast<size_t>(j)]);
            m[static_cast<size_t>(j)] = (dl * dr > 0.0) ? (0.5 * (dl + dr)) : 0.0;
        }
    }
    for (int j = 0; j < K; ++j) {
        const double dsec = inv_dx * (kv[static_cast<size_t>(j) + 1] - kv[static_cast<size_t>(j)]);
        if (dsec == 0.0) { m[static_cast<size_t>(j)] = 0.0; m[static_cast<size_t>(j) + 1] = 0.0; continue; }
        const double phi = m[static_cast<size_t>(j)] / dsec;
        const double psi = m[static_cast<size_t>(j) + 1] / dsec;
        const double r2 = phi * phi + psi * psi;
        if (r2 > 9.0) {
            const double tau = 3.0 / std::sqrt(r2);
            m[static_cast<size_t>(j)]     = tau * phi * dsec;
            m[static_cast<size_t>(j) + 1] = tau * psi * dsec;
        }
    }
    const double dx = 1.0 / static_cast<double>(K);
    const double t2 = t * t;
    const double h00 = t2 * (2.0 * t - 3.0) + 1.0;
    const double h10 = t * (t - 1.0) * (t - 1.0);
    const double h01 = t2 * (3.0 - 2.0 * t);
    const double h11 = t2 * (t - 1.0);
    return h00 * v0 + h01 * v1 + dx * (h10 * m[static_cast<size_t>(i)] + h11 * m[static_cast<size_t>(i) + 1]);
}

struct OtRefCtx {
    const std::vector<double>* kv;   /* f32 knot values promoted to double */
    int W, H, rw, rh;
    const float* resid;              /* may be null */
    const float* skin;               /* may be null */
    FditOtToneCurveConfig cfg;
};

/* Exact FP64 mirror of fdit_ot_tone_curve_kernel per-pixel math. */
static void ref_pixel(const float* in_img, const OtRefCtx& c, int64_t idx, float out[3]) {
    const int xpix = static_cast<int>(idx % c.W);
    const int ypix = static_cast<int>(idx / c.W);

    const double o_r = ref_sanitize(in_img[static_cast<size_t>(idx) * 3]);
    const double o_g = ref_sanitize(in_img[static_cast<size_t>(idx) * 3 + 1]);
    const double o_b = ref_sanitize(in_img[static_cast<size_t>(idx) * 3 + 2]);

    double rres = 0.0;
    if (c.resid != nullptr) {
        double fx = (static_cast<double>(xpix) + 0.5) * static_cast<double>(c.rw) / static_cast<double>(c.W) - 0.5;
        double fy = (static_cast<double>(ypix) + 0.5) * static_cast<double>(c.rh) / static_cast<double>(c.H) - 0.5;
        fx = std::fmin(std::fmax(fx, 0.0), static_cast<double>(c.rw - 1));   /* edge-clamp BEFORE floor (mirrors kernel) */
        fy = std::fmin(std::fmax(fy, 0.0), static_cast<double>(c.rh - 1));
        const double flx = std::floor(fx), fly = std::floor(fy);
        int ix0 = static_cast<int>(flx); if (ix0 < 0) ix0 = 0; if (ix0 > c.rw - 1) ix0 = c.rw - 1;
        int iy0 = static_cast<int>(fly); if (iy0 < 0) iy0 = 0; if (iy0 > c.rh - 1) iy0 = c.rh - 1;
        const int ix1 = (ix0 + 1 < c.rw) ? (ix0 + 1) : (c.rw - 1);
        const int iy1 = (iy0 + 1 < c.rh) ? (iy0 + 1) : (c.rh - 1);
        const double txw = fx - flx, tyw = fy - fly;
        const auto R = [&](int yy, int xx) { return static_cast<double>(c.resid[static_cast<size_t>(yy) * c.rw + xx]); };
        const double ra = R(iy0, ix0) + (R(iy0, ix1) - R(iy0, ix0)) * txw;
        const double rb = R(iy1, ix0) + (R(iy1, ix1) - R(iy1, ix0)) * txw;
        rres = ra + (rb - ra) * tyw;
        if (!std::isfinite(rres)) rres = 0.0;
        rres = std::fmin(std::fmax(rres, -static_cast<double>(c.cfg.residual_bound)),
                         static_cast<double>(c.cfg.residual_bound));
    }

    double lr, lg, lb;
    if (c.cfg.input_is_linear == 0) {
        lr = ref_srgb_to_lin(o_r); lg = ref_srgb_to_lin(o_g); lb = ref_srgb_to_lin(o_b);
    } else { lr = o_r; lg = o_g; lb = o_b; }

    double gr, gg, gb;   /* graded result in the linear domain */
    if (c.cfg.color_mode == 0) {
        const double Y = ref_clamp01(0.2126 * lr + 0.7152 * lg + 0.0722 * lb);
        const double T_Y = ref_T(*c.kv, c.cfg.interp_mode, Y);
        const double Y_out = ref_clamp01(T_Y + rres);
        const double denom = (Y > static_cast<double>(c.cfg.eps_ratio)) ? Y : static_cast<double>(c.cfg.eps_ratio);
        const double scale = Y_out / denom;
        gr = std::fmin(std::fmax(lr * scale, 0.0), 1.0);
        gg = std::fmin(std::fmax(lg * scale, 0.0), 1.0);
        gb = std::fmin(std::fmax(lb * scale, 0.0), 1.0);
    } else {
        double L, A, B;
        ref_oklab_fwd(lr, lg, lb, L, A, B);
        const double Lc = ref_clamp01(L);
        const double T_L = ref_T(*c.kv, c.cfg.interp_mode, Lc);
        const double L_out = ref_clamp01(T_L + rres);
        const double ldenom = std::fmax(L, static_cast<double>(c.cfg.eps_ratio));
        const double c_scale = std::fmin(1.0, L_out / ldenom);
        ref_oklab_inv(L_out, A * c_scale, B * c_scale, gr, gg, gb);
        gr = ref_clamp01(gr); gg = ref_clamp01(gg); gb = ref_clamp01(gb);
    }

    if (c.cfg.input_is_linear == 0) {
        gr = ref_lin_to_srgb(gr); gg = ref_lin_to_srgb(gg); gb = ref_lin_to_srgb(gb);
    }

    double skinv = 0.0;
    if (c.skin != nullptr) skinv = ref_sanitize(c.skin[static_cast<size_t>(idx)]);
    const double wgt = static_cast<double>(c.cfg.strength) * (1.0 - skinv);
    out[0] = static_cast<float>(o_r + (gr - o_r) * wgt);
    out[1] = static_cast<float>(o_g + (gg - o_g) * wgt);
    out[2] = static_cast<float>(o_b + (gb - o_b) * wgt);
}

/* f32 ULP magnitude at x (for the FP-representation-noise floor in inversion counts). */
static float fulp(float x) {
    const float nx = std::nextafterf(x, std::numeric_limits<float>::infinity());
    return std::fabs(nx - x);
}

/* Build a valid test config from defaults with overrides applied by the caller. */
static FditOtToneCurveConfig make_cfg() {
    FditOtToneCurveConfig cfg;
    fdit_ot_tone_curve_default_config(&cfg);
    return cfg;
}

/* Build extreme logits linspace(-50, +50) over K knots and run the public API. */
static bool build_extreme_knots(int K, std::vector<float>& knots_out) {
    std::vector<float> logits(static_cast<size_t>(K), 0.0f);
    for (int i = 0; i < K; ++i) {
        logits[static_cast<size_t>(i)] = static_cast<float>(-50.0 + (100.0 * static_cast<double>(i)) / static_cast<double>(K - 1));
    }
    knots_out.resize(static_cast<size_t>(K) + 1);
    return fdit_ot_tone_curve_build_knots_f32(logits.data(), K, 1e-3f, knots_out.data()) == 0;
}

/* -------------------------------------------------------------------------- */
static void test_defaults_and_build_knots_guards() {
    FditOtToneCurveConfig cfg;
    std::memset(&cfg, 0x7F, sizeof(cfg));   /* poison everything first */
    fdit_ot_tone_curve_default_config(&cfg);
    CHECK(cfg.num_knots == 16 && cfg.eps_density == 1e-3f && cfg.eps_ratio == 1e-4f &&
          cfg.residual_bound == 0.15f && cfg.interp_mode == 1 && cfg.color_mode == 0 &&
          cfg.input_is_linear == 0 && cfg.strength == 1.0f, "default config fields");
    fdit_ot_tone_curve_default_config(nullptr);   /* NULL-safe: must not crash */
    ++g_pass;

    /* build_knots fail-closed guards */
    std::vector<float> lg(16, 0.5f), kn(17);
    CHECK(fdit_ot_tone_curve_build_knots_f32(nullptr, 16, 1e-3f, kn.data()) == -1, "null logits -> -1");
    CHECK(fdit_ot_tone_curve_build_knots_f32(lg.data(), 16, 1e-3f, nullptr) == -1, "null out -> -1");
    CHECK(fdit_ot_tone_curve_build_knots_f32(lg.data(), 3, 1e-3f, kn.data()) == -2, "K=3 -> -2");
    CHECK(fdit_ot_tone_curve_build_knots_f32(lg.data(), 257, 1e-3f, kn.data()) == -2, "K=257 -> -2");
    CHECK(fdit_ot_tone_curve_build_knots_f32(lg.data(), 16, 0.0f, kn.data()) == -2, "eps=0 -> -2");
    CHECK(fdit_ot_tone_curve_build_knots_f32(lg.data(), 16, -1e-3f, kn.data()) == -2, "eps<0 -> -2");
    const float nanv = std::numeric_limits<float>::quiet_NaN();
    const float infv = std::numeric_limits<float>::infinity();
    CHECK(fdit_ot_tone_curve_build_knots_f32(lg.data(), 16, nanv, kn.data()) == -2, "eps NaN -> -2");
    lg[5] = nanv;
    CHECK(fdit_ot_tone_curve_build_knots_f32(lg.data(), 16, 1e-3f, kn.data()) == -2, "NaN logit -> -2");
    lg[5] = infv;
    CHECK(fdit_ot_tone_curve_build_knots_f32(lg.data(), 16, 1e-3f, kn.data()) == -2, "Inf logit -> -2");

    /* Valid builds across the K range with extreme logits: exact endpoints + strictness */
    for (int K : {4, 8, 16, 64, 256}) {
        std::vector<float> kv;
        CHECK(build_extreme_knots(K, kv), "build extreme K=%d rc", K);
        if (kv.size() != static_cast<size_t>(K) + 1) { ++g_fail; continue; }
        bool strict = true, inrange = true;
        for (int i = 0; i <= K; ++i) {
            if (!std::isfinite(kv[static_cast<size_t>(i)]) || kv[static_cast<size_t>(i)] < 0.0f || kv[static_cast<size_t>(i)] > 1.0f) inrange = false;
            if (i > 0 && !(kv[static_cast<size_t>(i)] > kv[static_cast<size_t>(i) - 1])) strict = false;   /* ZERO tolerance */
        }
        CHECK(strict, "knot table strictly increasing (exact f32) K=%d", K);
        CHECK(inrange, "knots finite within [0,1] K=%d", K);
        CHECK(kv[0] == 0.0f && kv[static_cast<size_t>(K)] == 1.0f, "c_0==0 and c_K==1 exactly K=%d", K);
    }

    /* rgb_f32 argument guards on a small valid image */
    const int W = 8, H = 8;
    const size_t npix = static_cast<size_t>(W) * H;
    std::vector<float> img(npix * 3, 0.5f), poison(npix * 3, nan_poison());
    std::vector<float> kv;
    CHECK(build_extreme_knots(16, kv), "guard-test knots");
    DevF32 din, dout, dknots;
    CHECK(din.upload(img) && dout.upload(poison) && dknots.upload(kv), "guard buffers upload");
    if (!din.d || !dout.d || !dknots.d) return;

    FditOtToneCurveConfig good = make_cfg();
    CHECK(fdit_ot_tone_curve_rgb_f32(nullptr, dout.d, W, H, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "null in -> -2");
    CHECK(fdit_ot_tone_curve_rgb_f32(din.d, nullptr, W, H, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "null out -> -2");
    CHECK(fdit_ot_tone_curve_rgb_f32(din.d, dout.d, W, H, nullptr, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "null knots -> -2");
    CHECK(fdit_ot_tone_curve_rgb_f32(din.d, dout.d, W, H, dknots.d, nullptr, 0, 0, nullptr, nullptr, nullptr) == -2, "null cfg -> -2");
    CHECK(fdit_ot_tone_curve_rgb_f32(din.d, dout.d, 0, H, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "width=0 -> -2");
    CHECK(fdit_ot_tone_curve_rgb_f32(din.d, dout.d, W, -3, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "height<0 -> -2");
    CHECK(fdit_ot_tone_curve_rgb_f32(din.d, dout.d, 70000, H, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "width>maxdim -> -2");

    /* Misalignment: pass base+1 byte for each device float pointer class. */
    DevRaw extra;
    CHECK(extra.alloc((npix * 3 + 8) * sizeof(float)), "extra alloc for misalignment");
    if (extra.d) {
        const float* mis = reinterpret_cast<const float*>(reinterpret_cast<char*>(extra.d) + 1);
        CHECK(fdit_ot_tone_curve_rgb_f32(mis, dout.d, W, H, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "misaligned in -> -2");
        CHECK(fdit_ot_tone_curve_rgb_f32(din.d, const_cast<float*>(mis), W, H, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "misaligned out -> -2");
        extra.reset();
    }

    /* Partial overlap rejected; exact full aliasing accepted. */
    {
        std::vector<float> big(npix * 3 + 16);
        for (size_t i = 0; i < big.size(); ++i) big[i] = 0.5f;
        DevF32 dbig;
        CHECK(dbig.upload(big), "overlap buffer upload");
        if (dbig.d) {
            float* in_p = dbig.d;
            float* partial_out = dbig.d + 3;   /* overlaps but is not identical */
            CHECK(fdit_ot_tone_curve_rgb_f32(in_p, partial_out, W, H, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr) == -2, "partial overlap -> -2");
            const int32_t rc_alias = fdit_ot_tone_curve_rgb_f32(in_p, in_p, W, H, dknots.d, nullptr, 0, 0, nullptr, &good, nullptr);
            CHECK(rc_alias == 0, "full aliasing accepted rc=%d", rc_alias);
            dbig.reset();
        }
    }

    /* Invalid cfg fields each fail closed with -2. */
    {
        auto expect_bad = [&](const char* what, const FditOtToneCurveConfig& bad) {
            const int32_t rc = fdit_ot_tone_curve_rgb_f32(din.d, dout.d, W, H, dknots.d, nullptr, 0, 0, nullptr, &bad, nullptr);
            CHECK(rc == -2, "%s -> -2 (got %d)", what, rc);
        };
        FditOtToneCurveConfig bad;
        bad = good; bad.num_knots = 3;        expect_bad("num_knots=3", bad);
        bad = good; bad.num_knots = 257;      expect_bad("num_knots=257", bad);
        bad = good; bad.eps_density = 0.0f;   expect_bad("eps_density=0", bad);
        bad = good; bad.eps_density = nanv;   expect_bad("eps_density NaN", bad);
        bad = good; bad.eps_ratio = -1e-4f;   expect_bad("eps_ratio<0", bad);
        bad = good; bad.eps_ratio = infv;     expect_bad("eps_ratio Inf", bad);
        bad = good; bad.residual_bound = -0.1f; expect_bad("residual_bound<0", bad);
        bad = good; bad.residual_bound = nanv;  expect_bad("residual_bound NaN", bad);
        bad = good; bad.interp_mode = 2;      expect_bad("interp_mode=2", bad);
        bad = good; bad.color_mode = 3;       expect_bad("color_mode=3", bad);
        bad = good; bad.input_is_linear = 7;  expect_bad("input_is_linear=7", bad);
        bad = good; bad.strength = 1.5f;      expect_bad("strength=1.5", bad);
        bad = good; bad.strength = nanv;      expect_bad("strength NaN", bad);

        /* Residual dims validated only when the residual buffer is provided. */
        std::vector<float> res(9 * 7, 0.1f);
        DevF32 dres;
        CHECK(dres.upload(res), "resid upload");
        if (dres.d) {
            CHECK(fdit_ot_tone_curve_rgb_f32(din.d, dout.d, W, H, dknots.d, dres.d, 0, 7, nullptr, &good, nullptr) == -2, "resid res_w=0 -> -2");
            CHECK(fdit_ot_tone_curve_rgb_f32(din.d, dout.d, W, H, dknots.d, dres.d, 9, -1, nullptr, &good, nullptr) == -2, "resid res_h<0 -> -2");
            /* resid NULL: garbage res dims must be ignored (accepted). */
            const int32_t rc_ok = fdit_ot_tone_curve_rgb_f32(din.d, dout.d, W, H, dknots.d, nullptr, 0, -5, nullptr, &good, nullptr);
            CHECK(rc_ok == 0, "resid NULL ignores res dims rc=%d", rc_ok);
            dres.reset();
        }
    }
}

/* -------------------------------------------------------------------------- */
static void test_strict_monotonicity() {
    /* Probe design: color_mode=0 gray pixels (y,y,y), linear input, strength=1, no
     * residual/skin => pipeline output g(y) = clamp(y * T(y) / max(y, eps_ratio)),
     * which is mathematically non-decreasing for ANY valid config (composition and
     * product of non-decreasing non-negative maps). Inversions are counted beyond an
     * 8-ULP f32 representation-noise floor (adjacent samples whose true difference is
     * below the representable floor cannot be ordered reliably); the knot table itself
     * is asserted strictly increasing with ZERO tolerance in build_extreme_knots tests. */
    const int W = 400, H = 250;                 /* N = 100k sorted luminance points */
    const size_t N = static_cast<size_t>(W) * H;
    const size_t npix3 = N * 3;

    for (int interp_mode : {0, 1}) {
        FditOtToneCurveConfig cfg = make_cfg();
        cfg.num_knots = 16;
        cfg.interp_mode = interp_mode;
        cfg.color_mode = 0;
        cfg.input_is_linear = 1;
        cfg.strength = 1.0f;

        std::vector<float> kv;
        CHECK(build_extreme_knots(16, kv), "monotonicity knots interp=%d", interp_mode);
        if (kv.size() != 17u) continue;

        std::vector<float> img(npix3), poison(npix3, nan_poison());
        for (size_t i = 0; i < N; ++i) {
            const float y = static_cast<float>(static_cast<double>(i) / static_cast<double>(N - 1));
            img[i * 3] = y; img[i * 3 + 1] = y; img[i * 3 + 2] = y;
        }
        DevF32 din, dout, dknots;
        if (!(din.upload(img) && dout.upload(poison) && dknots.upload(kv))) { ++g_fail; continue; }

        const int32_t rc = fdit_ot_tone_curve_rgb_f32(
            din.d, dout.d, W, H, dknots.d, nullptr, 0, 0, nullptr, &cfg, nullptr);
        CHECK(rc == 0, "monotonicity run interp=%d rc=%d", interp_mode, rc);
        std::vector<float> out;
        CHECK(dout.download(out), "monotonicity download interp=%d", interp_mode);
        if (out.size() != npix3) continue;

        bool finite_range = true;
        int raw_decreases = 0;
        int inv_beyond_floor = 0;
        for (size_t i = 0; i < N; ++i) {
            const float v = out[i * 3];
            if (std::isnan(v) || !std::isfinite(v) || v < 0.0f || v > 1.0f || float_bits(v) == float_bits(nan_poison())) {
                finite_range = false; break;
            }
            if (i + 1 < N) {
                const float w = out[(i + 1) * 3];
                if (w < v) ++raw_decreases;   /* strict monotonicity probe: must remain zero */
                const float tol = 8.0f * std::max(fulp(std::fabs(v)), fulp(std::fabs(w)));
                if (static_cast<double>(w) < static_cast<double>(v) - static_cast<double>(tol)) ++inv_beyond_floor;
            }
        }
        CHECK(finite_range, "monotonicity outputs finite within [0,1], no poison interp=%d", interp_mode);
        CHECK(raw_decreases == 0, "ZERO raw adjacent decreases across %zu sorted points interp=%d (count=%d)", N, interp_mode, raw_decreases);
        CHECK(inv_beyond_floor == 0, "ZERO inversions beyond FP noise floor across %zu sorted points interp=%d (count=%d)", N, interp_mode, inv_beyond_floor);
        std::printf("[mono] interp=%d: raw adjacent decreases (sub-ULP noise) = %d, inversions beyond floor = %d\n",
                    interp_mode, raw_decreases, inv_beyond_floor);

        din.reset(); dout.reset(); dknots.reset();
    }
}

/* -------------------------------------------------------------------------- */
static void test_parity_matrix() {
    const int W = 64, H = 48;
    const int RW = 9, RH = 7;   /* non-integer residual scale exercises bilinear coords */
    const size_t npix = static_cast<size_t>(W) * H;
    const size_t npix3 = npix * 3;

    std::vector<float> img(npix3), poison(npix3, nan_poison());
    for (size_t i = 0; i < npix3; ++i) {
        float v = frand() * 0.7f + 0.5f;             /* mostly inside [0,1] */
        img[i] = v;
    }
    /* Inject adversarial values: out-of-range and non-finite (sanitize parity). */
    img[3] = -0.2f; img[4] = 1.3f; img[5] = std::numeric_limits<float>::quiet_NaN();
    img[npix3 - 3] = std::numeric_limits<float>::infinity();
    img[npix3 - 2] = -std::numeric_limits<float>::infinity();
    img[npix3 - 1] = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> res(static_cast<size_t>(RW) * RH), skin(npix);
    for (size_t i = 0; i < res.size(); ++i) res[i] = frand() * 2.0f;         /* +/- clamp active */
    for (size_t i = 0; i < skin.size(); ++i) skin[i] = frand() - 0.25f;      /* [0,1] clamp active */

    std::vector<float> kv;
    CHECK(build_extreme_knots(16, kv), "parity knots");
    if (kv.size() != 17u) return;

    std::vector<double> kv_d(kv.begin(), kv.end());   /* f32 values promoted to double */

    DevF32 din, dknots, dres, dskin;
    if (!(din.upload(img) && dknots.upload(kv) && dres.upload(res) && dskin.upload(skin))) { ++g_fail; return; }

    double worst_abs = 0.0;
    int worst_combo_rc = -999;

    for (int color_mode : {0, 1}) {
        for (int input_is_linear : {0, 1}) {
            for (int interp_mode : {0, 1}) {
                for (int use_resid : {0, 1}) {
                    for (int use_skin : {0, 1}) {
                        FditOtToneCurveConfig cfg = make_cfg();
                        cfg.color_mode = color_mode;
                        cfg.input_is_linear = input_is_linear;
                        cfg.interp_mode = interp_mode;
                        cfg.strength = 0.7f;              /* partial dry/wet blend */
                        cfg.residual_bound = 0.25f;       /* tighter than default so clamp is visible */

                        DevF32 dout;
                        if (!dout.upload(poison)) { ++g_fail; continue; }   /* NaN-poison before run (hygiene rule 3) */

                        const int32_t rc = fdit_ot_tone_curve_rgb_f32(
                            din.d, dout.d, W, H, dknots.d,
                            use_resid ? dres.d : nullptr, use_resid ? RW : 0, use_resid ? RH : 0,
                            use_skin ? dskin.d : nullptr, &cfg, nullptr);
                        if (rc != 0) { worst_combo_rc = rc; ++g_fail; dout.reset(); continue; }

                        std::vector<float> got;
                        if (!dout.download(got) || got.size() != npix3) { ++g_fail; dout.reset(); continue; }

                        OtRefCtx ctx{&kv_d, W, H, RW, RH, use_resid ? res.data() : nullptr, use_skin ? skin.data() : nullptr, cfg};
                        double max_abs = 0.0;
                        bool bad_nan = false;
                        for (size_t i = 0; i < npix; ++i) {
                            float exp3[3];
                            ref_pixel(img.data(), ctx, static_cast<int64_t>(i), exp3);
                            for (int ch = 0; ch < 3; ++ch) {
                                const float g = got[i * 3 + static_cast<size_t>(ch)];
                                if (std::isnan(g) || float_bits(g) == float_bits(nan_poison())) { bad_nan = true; break; }
                                max_abs = std::max(max_abs, std::fabs(static_cast<double>(g) - static_cast<double>(exp3[ch])));
                            }
                            if (bad_nan) break;
                        }
                        CHECK(!bad_nan, "no NaN/poison in output cm=%d lin=%d im=%d r=%d s=%d", color_mode, input_is_linear, interp_mode, use_resid, use_skin);
                        CHECK(max_abs < 1e-4, "CPU FP64 parity max_abs=%.3e cm=%d lin=%d im=%d r=%d s=%d", max_abs, color_mode, input_is_linear, interp_mode, use_resid, use_skin);
                        if (max_abs > worst_abs) worst_abs = max_abs;

                        /* In-place == out-of-place bit-exactness on a subset of combos. */
                        if ((color_mode == 1 && interp_mode == 1 && use_resid && use_skin) ||
                            (color_mode == 0 && interp_mode == 0 && !use_resid && !use_skin)) {
                            DevF32 din2;
                            if (din2.upload(img)) {   /* fresh copy aliased as both in and out */
                                const int32_t rc_ip = fdit_ot_tone_curve_rgb_f32(
                                    din2.d, din2.d, W, H, dknots.d,
                                    use_resid ? dres.d : nullptr, use_resid ? RW : 0, use_resid ? RH : 0,
                                    use_skin ? dskin.d : nullptr, &cfg, nullptr);
                                CHECK(rc_ip == 0, "in-place run rc=%d", rc_ip);
                                std::vector<float> ip_out;
                                if (rc_ip == 0 && din2.download(ip_out) && ip_out.size() == npix3) {
                                    bool bit_eq = true;
                                    for (size_t k = 0; k < npix3 && bit_eq; ++k) {
                                        if (float_bits(ip_out[k]) != float_bits(got[k])) bit_eq = false;
                                    }
                                    CHECK(bit_eq, "in-place == out-of-place bit-exact cm=%d lin=%d im=%d r=%d s=%d", color_mode, input_is_linear, interp_mode, use_resid, use_skin);
                                } else { ++g_fail; }
                                din2.reset();
                            } else { ++g_fail; }
                        }
                        dout.reset();
                    }
                }
            }
        }
    }
    std::printf("[parity] worst CPU FP64 max_abs across matrix = %.3e%s\n", worst_abs, worst_combo_rc == -999 ? "" : " (with rc failures)");

    din.reset(); dknots.reset(); dres.reset(); dskin.reset();
}

/* -------------------------------------------------------------------------- */
static void test_graph_capture_replay() {
    const int W = 32, H = 32;
    const size_t npix = static_cast<size_t>(W) * H;
    const size_t npix3 = npix * 3;

    std::vector<float> img(npix3), poison(npix3, nan_poison());
    for (size_t i = 0; i < npix3; ++i) img[i] = frand() * 0.5f + 0.5f;

    std::vector<float> kv;
    CHECK(build_extreme_knots(16, kv), "graph knots");
    if (kv.size() != 17u) return;

    FditOtToneCurveConfig cfg = make_cfg();   /* PCHIP Rec.709 sRGB strength=1 */

    DevF32 din, dknots;
    std::vector<float> dref;
    if (!(din.upload(img) && dknots.upload(kv))) { ++g_fail; return; }

    /* Reference run outside capture. */
    {
        DevF32 dtmp;
        if (!dtmp.upload(poison)) { ++g_fail; return; }   /* poison before run */
        const int32_t rc = fdit_ot_tone_curve_rgb_f32(din.d, dtmp.d, W, H, dknots.d, nullptr, 0, 0, nullptr, &cfg, nullptr);
        CHECK(rc == 0, "graph reference run rc=%d", rc);
        if (rc == 0) CHECK(dtmp.download(dref), "graph reference download");
        dtmp.reset();
    }

    cudaStream_t s = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    bool ok = true;
    ok = ok && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
    DevF32 dout;
    ok = ok && dout.upload(poison);   /* NaN-poison device output BEFORE capture (hygiene rule 3) */

    if (ok) {
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
        const int32_t rc = fdit_ot_tone_curve_rgb_f32(din.d, dout.d, W, H, dknots.d, nullptr, 0, 0, nullptr, &cfg, s);
        CHECK(rc == 0, "captured launch rc=%d", rc);
        CHECK(cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr, "end capture");
        if (graph) {
            CHECK(cudaGraphInstantiate(&gexec, graph, 0) == cudaSuccess && gexec != nullptr, "instantiate graph exec");
        } else { ok = false; }
    }

    if (ok && gexec) {
        for (int replay = 0; replay < 2; ++replay) {
            /* Re-poison the output buffer before each replay via an ordered async copy. */
            CHECK(cudaMemcpyAsync(dout.d, poison.data(), npix3 * sizeof(float), cudaMemcpyHostToDevice, s) == cudaSuccess, "re-poison replay %d", replay);
            CHECK(cudaGraphLaunch(gexec, s) == cudaSuccess, "graph launch replay %d", replay);
            CHECK(cudaStreamSynchronize(s) == cudaSuccess, "sync replay %d", replay);

            std::vector<float> got;
            CHECK(dout.download(got), "download replay %d", replay);
            if (got.size() != npix3) continue;
            bool match = true, no_poison = true;
            for (size_t k = 0; k < npix3 && (match || no_poison); ++k) {
                if (std::isnan(got[k]) || float_bits(got[k]) == float_bits(nan_poison())) no_poison = false;
                if (match && (k >= dref.size() || float_bits(got[k]) != float_bits(dref[k]))) match = false;
            }
            CHECK(no_poison, "no NaN/poison bits remain after replay %d", replay);
            CHECK(match && !dref.empty(), "graph replay bit-exact vs non-captured run %d", replay);
        }
    }

    if (gexec) cudaGraphExecDestroy(gexec);
    if (graph) cudaGraphDestroy(graph);
    if (s) cudaStreamDestroy(s);
    din.reset(); dknots.reset(); dout.reset(); dref.clear();
}

/* -------------------------------------------------------------------------- */
static void test_vram_leak() {
    const int W = 96, H = 64;
    const size_t npix = static_cast<size_t>(W) * H;
    const size_t npix3 = npix * 3;

    std::vector<float> img(npix3, 0.5f), poison(npix3, nan_poison()), res(12 * 10, 0.05f), skin(npix, 0.25f);
    std::vector<float> kv;
    CHECK(build_extreme_knots(16, kv), "leak knots");
    if (kv.size() != 17u) return;

    FditOtToneCurveConfig cfg = make_cfg();

    /* One warmup cycle first (hygiene rule 4), then assert delta == 0 per cycle. */
    {
        DevF32 a, b, c, d, e;
        if (!(a.upload(img) && b.upload(poison) && c.upload(kv) && d.upload(res) && e.upload(skin))) { ++g_fail; return; }
        const int32_t rc = fdit_ot_tone_curve_rgb_f32(a.d, b.d, W, H, c.d, d.d, 12, 10, e.d, &cfg, nullptr);
        CHECK(rc == 0, "leak warmup rc=%d", rc);
        std::vector<float> out;
        CHECK(b.download(out), "leak warmup download");
        a.reset(); b.reset(); c.reset(); d.reset(); e.reset(); out.clear(); out.shrink_to_fit();
    }

    const size_t base_vram = query_used_vram();
    bool leak_ok = true;
    for (int cycle = 0; cycle < 5; ++cycle) {
        DevF32 a, b, c, d, e;
        if (!(a.upload(img) && b.upload(poison) && c.upload(kv) && d.upload(res) && e.upload(skin))) { ++g_fail; leak_ok = false; break; }
        const int32_t rc = fdit_ot_tone_curve_rgb_f32(a.d, b.d, W, H, c.d, d.d, 12, 10, e.d, &cfg, nullptr);
        if (rc != 0) { ++g_fail; leak_ok = false; }
        std::vector<float> out;
        if (!b.download(out)) { ++g_fail; leak_ok = false; }
        a.reset(); b.reset(); c.reset(); d.reset(); e.reset(); out.clear(); out.shrink_to_fit();
        if (query_used_vram() != base_vram) leak_ok = false;   /* delta must be exactly 0 B */
    }
    CHECK(leak_ok, "0 B VRAM leak across 5 cycles after warmup");
}

/* -------------------------------------------------------------------------- */
static void test_26mp_benchmark() {
    const int W = 6240, H = 4160;                     /* live 26MP frame */
    const size_t npix = static_cast<size_t>(W) * H;   /* 25,958,400 pixels */
    const size_t npix3 = npix * 3;                    /* 77,875,200 floats ~ 297 MiB */

    std::vector<float> img(npix3);
    for (size_t i = 0; i < npix3; ++i) img[i] = frand() * 0.5f + 0.5f;

    std::vector<float> kv;
    CHECK(build_extreme_knots(16, kv), "bench knots");
    if (kv.size() != 17u) return;

    FditOtToneCurveConfig cfg = make_cfg();

    DevF32 din, dknots;
    DevRaw dout_raw;
    if (!(din.upload(img) && dknots.upload(kv) && dout_raw.alloc(npix3 * sizeof(float)))) { ++g_fail; return; }
    float* dout = static_cast<float*>(dout_raw.d);

    /* Warmup once before timing (hygiene rule 4). */
    int32_t rc = fdit_ot_tone_curve_rgb_f32(din.d, dout, W, H, dknots.d, nullptr, 0, 0, nullptr, &cfg, nullptr);
    CHECK(rc == 0, "bench warmup rc=%d", rc);
    if (rc != 0) return;
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench warmup sync");

    double best_ms = 1e300, med_ms = 0.0;
    std::vector<double> samples;
    for (int run = 0; run < 5; ++run) {
        const auto t0 = std::chrono::steady_clock::now();
        rc = fdit_ot_tone_curve_rgb_f32(din.d, dout, W, H, dknots.d, nullptr, 0, 0, nullptr, &cfg, nullptr);
        CHECK(rc == 0, "bench run %d rc=%d", run, rc);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "bench run %d sync", run);
        if (rc != 0) return;
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(ms);
        best_ms = std::min(best_ms, ms);
    }
    std::sort(samples.begin(), samples.end());
    med_ms = samples[samples.size() / 2];

    /* Spot-check output sanity (finite + [0,1] on a coarse sample). */
    std::vector<float> spot(npix3);
    CHECK(cudaMemcpy(spot.data(), dout, npix3 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "bench D2H");
    bool sane = true;
    for (size_t i = 0; i < npix3; i += 999983u) {
        const float v = spot[i];
        if (std::isnan(v) || !std::isfinite(v) || v < 0.0f || v > 1.0f) { sane = false; break; }
    }
    CHECK(sane, "26MP outputs finite within [0,1] on sampled pixels");

    std::printf("[bench] fdit_ot_tone_curve_rgb_f32 26MP (%dx%d): warm wall_ms min=%.3f median=%.3f (limit 5.0)\n", W, H, best_ms, med_ms);
    CHECK(best_ms < 5.0, "warm wall_ms %.3f < 5.0 on RTX 5060 Ti", best_ms);

    din.reset(); dknots.reset(); dout_raw.reset();
}

} /* namespace */

int main() {
    test_defaults_and_build_knots_guards();
    test_strict_monotonicity();
    test_parity_matrix();
    test_graph_capture_replay();
    test_vram_leak();
    test_26mp_benchmark();
    std::printf("\ntest_ot_tone: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
