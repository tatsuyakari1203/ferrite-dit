/*
 * Wave FD-W21b -- Pure-CUDA Monotonic Fritsch-Carlson Cubic Hermite Parametric
 * Tone Curve & Per-Channel RGB/Luma Masked Curve Engine unit tests. Covers:
 * struct sizes (136B/568B) + default_config + NULL-safety; every -1/-2 error
 * code (NULL, bad dims, non-monotonic x, NaN cfg, misaligned <4B, partial
 * overlap dst==mask / dst==protect rejected, dst==src in-place PASS); exact
 * monotonicity preservation on an S-curve (no overshoot/ringing); FP64 CPU
 * reference parity <= 2e-4 for preserve_chroma {0,1} x input_is_linear {0,1};
 * exact 0-ULP invariance (protect / opacity=0 / mask=0); NaN/Inf/1e38f
 * sanitization; CUDA Graph capture/replay with 0x7FC00001u qNaN poison; live
 * 26MP (6240x4160) latency benchmark (< 3 ms, warm-up first) + 3-cycle 0 B
 * VRAM leak check (cudaMemGetInfo delta == 0 after warm-up).
 *
 * CUDA test hygiene: every device call goes through cudaMalloc + cudaMemcpy
 * (never host .data() into kernels), every memcpy byte count is multiplied by
 * sizeof(T), output buffers are poisoned/zeroed before graph capture & replay
 * (poison verified via uint32_t bit compare), std::isnan / std::isfinite are
 * used for NaN checks (never x != NAN), and cudaMemGetInfo deltas are asserted
 * == 0 across repeated cycles after a single warm-up cycle.
 */

#include "fdit_tone_curve.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) { ++g_pass; }                                                \
        else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__);      \
                 std::printf(__VA_ARGS__); std::printf("\n"); }                \
    } while (0)

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        const cudaError_t _e = (call);                                         \
        if (_e != cudaSuccess) {                                               \
            ++g_fail;                                                          \
            std::printf("FAIL %s:%d: CUDA error %s\n", __FILE__, __LINE__,     \
                        cudaGetErrorString(_e));                               \
        } else { ++g_pass; }                                                   \
    } while (0)

static uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }

static const uint32_t kQNaNBits = 0x7FC00001u; /* documented qNaN poison pattern */

/* H2D upload strictly via cudaMemcpy with sizeof-multiplied byte counts. */
static void upload_f32(float* d_dst, const std::vector<float>& h_src) {
    CHECK_CUDA(cudaMemcpy(d_dst, h_src.data(), h_src.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
}

static void download_f32(std::vector<float>& h_dst, const float* d_src, size_t n) {
    h_dst.resize(n);
    CHECK_CUDA(cudaMemcpy(h_dst.data(), d_src, n * sizeof(float), cudaMemcpyDeviceToHost));
}

/* Poison a device buffer with the qNaN bit pattern via H2D memcpy. */
static void poison_f32(float* d_buf, size_t n) {
    std::vector<uint32_t> poison(n, kQNaNBits);
    CHECK_CUDA(cudaMemcpy(d_buf, poison.data(), poison.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
}

/* ------------------------------------------------------------------ */
/* FP64 CPU reference: exact mirror of the kernel math                 */
/* ------------------------------------------------------------------ */

static double clamp01d(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

static double lin_to_srgb_d(double c) {
    c = clamp01d(c);
    if (c <= 0.0031308) return 12.92 * c;
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

static double srgb_to_linear_d(double c) {
    c = clamp01d(c);
    if (c <= 0.04045) return c / 12.92;
    double t = (c + 0.055) / 1.055;
    return std::pow(t, 2.4);
}

/* Fritsch-Carlson monotonic tangents in FP64 (mirrors library host code). */
static void fc_tangents_ref(const FditCurveChannel& ch, double* m_out) {
    const int n = ch.num_knots;
    if (n < 2) return;
    double dx[16], dy[16], d[16];
    for (int i = 0; i + 1 < n; ++i) {
        dx[i] = (double)ch.x[i + 1] - (double)ch.x[i];
        dy[i] = (double)ch.y[i + 1] - (double)ch.y[i];
        d[i] = dy[i] / dx[i];
    }
    m_out[0] = d[0];
    m_out[n - 1] = d[n - 2];
    for (int i = 1; i + 1 < n; ++i) {
        const double dl = d[i - 1], dr = d[i];
        if (dl * dr <= 0.0) { m_out[i] = 0.0; continue; }
        const double hl = dx[i - 1], hr = dx[i];
        const double w1 = 2.0 * hr + hl, w2 = hr + 2.0 * hl;
        m_out[i] = (w1 + w2) / (w1 / dl + w2 / dr);
    }
}

static double hermite_eval_ref(const FditCurveChannel& ch, const double* m, double t) {
    if (!ch.enabled || ch.num_knots < 2) return t;
    t = clamp01d(t);
    const int n = ch.num_knots;
    int i = 0;
    while (i + 1 < n && (double)ch.x[i + 1] < t) ++i;
    if (i > n - 2) i = n - 2;
    const double x0 = ch.x[i], x1 = ch.x[i + 1];
    const double h = x1 - x0;
    double s = (h > 0.0) ? (t - x0) / h : 0.0;
    s = std::min(1.0, std::max(0.0, s));
    const double s2 = s * s, s3 = s2 * s;
    const double h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s;
    const double h01 = -2 * s3 + 3 * s2,   h11 = s3 - s2;
    return ch.y[i] * h00 + m[i] * h * h10 + ch.y[i + 1] * h01 + m[i + 1] * h * h11;
}

struct CpuRefCache { double mt[16], rt[16], gt[16], bt[16]; };

static void ref_fill_cache(const FditToneCurveConfig& cfg, CpuRefCache& c) {
    fc_tangents_ref(cfg.master, c.mt);
    fc_tangents_ref(cfg.red, c.rt);
    fc_tangents_ref(cfg.green, c.gt);
    fc_tangents_ref(cfg.blue, c.bt);
}

/* Per-pixel FP64 reference mirroring fdit_tone_curve_kernel semantics. */
static void cpu_apply_pixel(const float* src3, const float* mask_opt, const float* protect_opt,
                            float* dst3, const FditToneCurveConfig& cfg, const CpuRefCache& rc) {
    const double r0 = std::isfinite(src3[0]) ? clamp01d(src3[0]) : 0.0;
    const double g0 = std::isfinite(src3[1]) ? clamp01d(src3[1]) : 0.0;
    const double b0 = std::isfinite(src3[2]) ? clamp01d(src3[2]) : 0.0;

    double m_val = mask_opt ? (std::isfinite(mask_opt[0]) ? mask_opt[0] : 0.0) : 1.0;
    if (cfg.invert_mask) m_val = 1.0 - m_val;
    m_val = clamp01d(m_val);
    const double p_val = protect_opt ? (std::isfinite(protect_opt[0]) ? protect_opt[0] : 0.0) : 0.0;

    const double t_eff = (double)cfg.opacity * m_val;
    if (p_val >= (double)cfg.protect_thresh || t_eff <= 0.0) {
        dst3[0] = src3[0]; dst3[1] = src3[1]; dst3[2] = src3[2]; /* bitwise passthrough */
        return;
    }

    double ro, go, bo;
    const bool srgb_dom = (cfg.input_is_linear == 0);

    if (cfg.preserve_chroma) {
        /* Mirror kernel: linear-domain luma ratio with smoothstep toe blend below Y_TOE. */
        const double rl = srgb_dom ? srgb_to_linear_d(r0) : r0;
        const double gl = srgb_dom ? srgb_to_linear_d(g0) : g0;
        const double bl = srgb_dom ? srgb_to_linear_d(b0) : b0;
        const double Y = clamp01d(0.2126 * rl + 0.7152 * gl + 0.0722 * bl);
        const double fy = hermite_eval_ref(cfg.master, rc.mt, Y); /* identity when disabled */

        const double Y_TOE = 0.05;
        double w = Y / Y_TOE;
        w = std::min(1.0, std::max(0.0, w));
        w = w * w * (3.0 - 2.0 * w);

        double ratio_hi = (Y > 1e-6) ? (fy / Y) : (cfg.master.enabled ? rc.mt[0] : 1.0);
        if (!(ratio_hi >= 0.0)) ratio_hi = 0.0;

        const double tr = hermite_eval_ref(cfg.master, rc.mt, rl);
        const double tg = hermite_eval_ref(cfg.master, rc.mt, gl);
        const double tb = hermite_eval_ref(cfg.master, rc.mt, bl);

        ro = clamp01d(tr + (rl * ratio_hi - tr) * w);
        go = clamp01d(tg + (gl * ratio_hi - tg) * w);
        bo = clamp01d(tb + (bl * ratio_hi - tb) * w);
        if (srgb_dom) { ro = lin_to_srgb_d(ro); go = lin_to_srgb_d(go); bo = lin_to_srgb_d(bo); }
    } else {
        /* Mirror kernel: master applied FIRST, then each channel's own curve. */
        auto eval_chain = [&](const FditCurveChannel& own, const double* om, double v) {
            if (!cfg.master.enabled && !own.enabled) return v; /* pure identity */
            double x = srgb_dom ? srgb_to_linear_d(v) : v;
            if (cfg.master.enabled) x = hermite_eval_ref(cfg.master, rc.mt, x);
            if (own.enabled) x = hermite_eval_ref(own, om, x);
            return srgb_dom ? lin_to_srgb_d(x) : x;
        };
        ro = eval_chain(cfg.red, rc.rt, r0);
        go = eval_chain(cfg.green, rc.gt, g0);
        bo = eval_chain(cfg.blue, rc.bt, b0);
    }

    dst3[0] = (float)(r0 + (ro - r0) * t_eff);
    dst3[1] = (float)(g0 + (go - g0) * t_eff);
    dst3[2] = (float)(b0 + (bo - b0) * t_eff);
}

/* Deterministic pseudo-random image fill (LCG), values in [lo, hi]. */
static void fill_image(std::vector<float>& img, size_t n, uint32_t& seed, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const double u = (double)((seed >> 8) & 0xFFFFFFu) / (double)0xFFFFFFu;
        img[i] = (float)(lo + (hi - lo) * u);
    }
}

/* ------------------------------------------------------------------ */
/* Test bodies                                                         */
/* ------------------------------------------------------------------ */

static void test_struct_sizes_and_defaults() {
    CHECK(sizeof(FditCurveChannel) == 136, "sizeof(FditCurveChannel)=%zu", sizeof(FditCurveChannel));
    CHECK(sizeof(FditToneCurveConfig) == 568, "sizeof(FditToneCurveConfig)=%zu", sizeof(FditToneCurveConfig));
    CHECK(alignof(FditCurveChannel) == 4, "alignof channel");
    CHECK(alignof(FditToneCurveConfig) == 4, "alignof config");

    FditToneCurveConfig cfg{};
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_tone_curve_default_config(&cfg);
    CHECK(cfg.master.num_knots == 2 && cfg.master.enabled == 1, "default master knots");
    CHECK(cfg.master.x[0] == 0.0f && cfg.master.x[1] == 1.0f, "default master x");
    CHECK(cfg.master.y[0] == 0.0f && cfg.master.y[1] == 1.0f, "default master y");
    CHECK(cfg.red.enabled == 1 && cfg.green.enabled == 1 && cfg.blue.enabled == 1, "default rgb enabled");
    CHECK(cfg.opacity == 1.0f, "default opacity=%f", cfg.opacity);
    CHECK(cfg.protect_thresh == 0.999f, "default protect=%f", cfg.protect_thresh);
    CHECK(cfg.preserve_chroma == 0 && cfg.invert_mask == 0 && cfg.input_is_linear == 0, "default flags");
    CHECK(cfg.reserved == 0, "default reserved");

    fdit_tone_curve_default_config(nullptr); /* NULL-safe no-op: must not crash */
    ++g_pass;
}

static FditToneCurveConfig make_scurve_cfg() {
    FditToneCurveConfig cfg{};
    fdit_tone_curve_default_config(&cfg);
    const float xs[5] = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f };
    const float ys[5] = { 0.0f, 0.15f, 0.5f, 0.85f, 1.0f };
    auto set = [&](FditCurveChannel& c) {
        c.num_knots = 5; c.enabled = 1;
        for (int i = 0; i < 5; ++i) { c.x[i] = xs[i]; c.y[i] = ys[i]; }
    };
    set(cfg.master); set(cfg.red); set(cfg.green); set(cfg.blue);
    return cfg;
}

static void test_error_codes() {
    const int W = 8, H = 4;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;

    float *d_src = nullptr, *d_dst = nullptr, *d_mask = nullptr, *d_prot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, npix * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prot, npix * sizeof(float)));

    std::vector<float> h(nfloat, 0.5f);
    upload_f32(d_src, h);

    const FditToneCurveConfig cfg = make_scurve_cfg();

    /* -1: NULL required pointers */
    CHECK(fdit_tone_curve_apply_rgb_f32(nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -1, "null src");
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, W, H, &cfg, 0) == -1, "null dst");
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, nullptr, 0) == -1, "null cfg");

    /* -2: bad dims */
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, 0, H, &cfg, 0) == -2, "w=0");
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, -1, &cfg, 0) == -2, "h<0");

    /* -2: invalid / non-finite cfg */
    { FditToneCurveConfig c2 = cfg; c2.red.x[2] = 0.2f; /* non-monotonic */
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "non-monotonic x"); }
    { FditToneCurveConfig c2 = cfg; c2.green.x[0] = 0.1f; /* endpoint != 0 */
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "x[0]!=0"); }
    { FditToneCurveConfig c2 = cfg; c2.blue.y[4] = 1.2f; /* y out of range */
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "y>1"); }
    { FditToneCurveConfig c2 = cfg; c2.master.x[3] = std::nanf("");
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "NaN x"); }
    { FditToneCurveConfig c2 = cfg; c2.master.num_knots = 1;
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "knots<2"); }
    { FditToneCurveConfig c2 = cfg; c2.reserved = 7;
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "reserved!=0"); }
    { FditToneCurveConfig c2 = cfg; c2.opacity = 1.5f;
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "opacity>1"); }
    { FditToneCurveConfig c2 = cfg; c2.protect_thresh = 0.2f;
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "protect<0.5"); }
    { FditToneCurveConfig c2 = cfg; c2.invert_mask = 2;
      CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "flag!=0/1"); }

    /* -2: misaligned (<4B) pointers (validation rejects before any dereference) */
    const float* mis_src = reinterpret_cast<const float*>(reinterpret_cast<char*>(const_cast<float*>(d_src)) + 1);
    float* mis_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(d_dst) + 1);
    CHECK(fdit_tone_curve_apply_rgb_f32(mis_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -2, "misaligned src");
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, mis_dst, W, H, &cfg, 0) == -2, "misaligned dst");

    /* -2: partial overlap -- dst==mask and dst==protect rejected */
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, d_prot, d_mask, W, H, &cfg, 0) == -2, "dst==mask");
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, d_prot, d_prot, W, H, &cfg, 0) == -2, "dst==protect");

    /* dst==src in-place is ALLOWED and must succeed with correct results */
    {
        uint32_t seed = 12345u;
        std::vector<float> img(nfloat);
        fill_image(img, nfloat, seed, 0.05f, 0.95f);
        upload_f32(d_src, img);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_src, W, H, &cfg, 0) == 0,
              "in-place dst==src accepted");
        std::vector<float> got(nfloat);
        download_f32(got, d_src, nfloat);
        CpuRefCache rc; ref_fill_cache(cfg, rc);
        bool match = true;
        for (size_t p = 0; p < npix; ++p) {
            float exp3[3];
            cpu_apply_pixel(&img[p * 3], nullptr, nullptr, exp3, cfg, rc);
            for (int c = 0; c < 3; ++c)
                if (std::fabs(got[p * 3 + c] - exp3[c]) > 2e-4f) match = false;
        }
        CHECK(match, "in-place result matches FP64 CPU reference");
    }

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

static void test_monotonicity_and_parity() {
    const int W = 64, H = 32;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    const FditToneCurveConfig cfg = make_scurve_cfg();
    CpuRefCache rc; ref_fill_cache(cfg, rc);

    /* Monotonicity: S-curve on a sorted luminance ramp must not overshoot/ring. */
    {
        std::vector<float> img(nfloat);
        for (size_t p = 0; p < npix; ++p) {
            const float v = (float)p / (float)(npix - 1);
            img[p * 3] = v; img[p * 3 + 1] = v; img[p * 3 + 2] = v;
        }
        upload_f32(d_src, img);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "monotonicity apply ok");
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);
        bool mono = true;
        for (size_t p = 1; p < npix; ++p)
            for (int c = 0; c < 3; ++c)
                if (got[p * 3 + c] < got[(p - 1) * 3 + c] - 1e-6f) mono = false;
        CHECK(mono, "S-curve output strictly non-decreasing (no ringing)");
    }

    /* FP64 parity for preserve_chroma {0,1} x input_is_linear {0,1}. */
    for (int chroma = 0; chroma <= 1; ++chroma) {
        for (int lin = 0; lin <= 1; ++lin) {
            FditToneCurveConfig c2 = cfg;
            c2.preserve_chroma = chroma;
            c2.input_is_linear = lin;
            uint32_t seed = 777u + (uint32_t)(chroma * 2 + lin);
            std::vector<float> img(nfloat);
            fill_image(img, nfloat, seed, 0.05f, 0.95f);
            upload_f32(d_src, img);
            CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == 0,
                  "parity apply ok chroma=%d lin=%d", chroma, lin);
            std::vector<float> got(nfloat);
            download_f32(got, d_dst, nfloat);
            CpuRefCache rc2; ref_fill_cache(c2, rc2);
            float max_abs = 0.0f;
            for (size_t p = 0; p < npix; ++p) {
                float exp3[3];
                cpu_apply_pixel(&img[p * 3], nullptr, nullptr, exp3, c2, rc2);
                for (int ch = 0; ch < 3; ++ch)
                    max_abs = std::max(max_abs, std::fabs(got[p * 3 + ch] - exp3[ch]));
            }
            CHECK(max_abs <= 2e-4f, "parity chroma=%d lin=%d max_abs=%.3e", chroma, lin, max_abs);
        }
    }

    cudaFree(d_src); cudaFree(d_dst);
}

static void test_zero_ulp_and_sanitization() {
    const int W = 32, H = 16;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr, *d_mask = nullptr, *d_prot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, npix * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prot, npix * sizeof(float)));

    FditToneCurveConfig cfg = make_scurve_cfg();

    /* Exact 0-ULP invariance: protect >= thresh forces bitwise source copy. */
    {
        uint32_t seed = 4242u;
        std::vector<float> img(nfloat), prot(npix), mask(npix, 1.0f);
        fill_image(img, nfloat, seed, 0.1f, 0.9f);
        for (size_t p = 0; p < npix; ++p) prot[p] = (p % 3 == 0) ? 1.0f : 0.0f;
        upload_f32(d_src, img); upload_f32(d_prot, prot); upload_f32(d_mask, mask);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, d_prot, d_dst, W, H, &cfg, 0) == 0,
              "zero-ulp apply ok");
        std::vector<float> got(nfloat), src_back(nfloat);
        download_f32(got, d_dst, nfloat); download_f32(src_back, d_src, nfloat);
        bool exact = true;
        for (size_t p = 0; p < npix; ++p) {
            if (prot[p] >= cfg.protect_thresh)
                for (int c = 0; c < 3; ++c)
                    if (f32_bits(got[p * 3 + c]) != f32_bits(src_back[p * 3 + c])) exact = false;
        }
        CHECK(exact, "protected pixels are exact 0-ULP copies");
    }

    /* opacity <= 0 => full bitwise passthrough. */
    {
        cfg.opacity = 0.0f;
        uint32_t seed = 99u;
        std::vector<float> img(nfloat);
        fill_image(img, nfloat, seed, 0.1f, 0.9f);
        upload_f32(d_src, img); poison_f32(d_dst, nfloat);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "opacity=0 apply ok");
        std::vector<float> got(nfloat), src_back(nfloat);
        download_f32(got, d_dst, nfloat); download_f32(src_back, d_src, nfloat);
        bool exact = true;
        for (size_t i = 0; i < nfloat; ++i)
            if (f32_bits(got[i]) != f32_bits(src_back[i])) exact = false;
        CHECK(exact, "opacity=0 gives exact bitwise passthrough");
        cfg.opacity = 1.0f;
    }

    /* NaN/Inf/1e38 sanitization: outputs must stay finite and in [0,1]. */
    {
        std::vector<float> img(nfloat);
        for (size_t i = 0; i < nfloat; ++i) {
            switch (i % 7) {
                case 0: img[i] = std::nanf(""); break;
                case 1: img[i] = INFINITY; break;
                case 2: img[i] = -INFINITY; break;
                case 3: img[i] = 1e38f; break;
                case 4: img[i] = -1e38f; break;
                default: img[i] = 0.5f; break;
            }
        }
        upload_f32(d_src, img); poison_f32(d_dst, nfloat);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "sanitize apply ok");
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);
        bool clean = true;
        for (size_t i = 0; i < nfloat; ++i) {
            if (std::isnan(got[i]) || !std::isfinite(got[i])) clean = false;
            if (got[i] < 0.0f || got[i] > 1.0f) clean = false;
        }
        CHECK(clean, "NaN/Inf/1e38 inputs sanitized to finite [0,1]");
    }

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

static void test_cuda_graph_replay() {
    const int W = 48, H = 24;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    FditToneCurveConfig cfg = make_scurve_cfg();
    uint32_t seed = 31337u;
    std::vector<float> img(nfloat);
    fill_image(img, nfloat, seed, 0.05f, 0.95f);
    upload_f32(d_src, img);

    /* Reference run (non-graph). */
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
          "graph ref apply ok");
    std::vector<float> ref(nfloat);
    download_f32(ref, d_dst, nfloat);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    /* Poison dst with qNaN before capture & before each replay; verify bits. */
    poison_f32(d_dst, nfloat);
    {
        std::vector<uint32_t> back(nfloat);
        CHECK_CUDA(cudaMemcpy(back.data(), d_dst, nfloat * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool poisoned = true;
        for (size_t i = 0; i < nfloat; ++i) if (back[i] != kQNaNBits) poisoned = false;
        CHECK(poisoned, "dst poisoned with 0x7FC00001u pre-capture");
    }

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int32_t rc = fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, stream);
    CHECK(rc == 0, "capture-time apply rc=%d", rc);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    bool replay_ok = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        poison_f32(d_dst, nfloat); /* zero/poison before every replay */
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);
        for (size_t i = 0; i < nfloat; ++i) {
            if (f32_bits(got[i]) != f32_bits(ref[i])) replay_ok = false;
            if (std::isnan(got[i])) replay_ok = false; /* no qNaN left behind */
        }
    }
    CHECK(replay_ok, "graph replay bit-exact vs direct launch across 3 cycles");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_src); cudaFree(d_dst);
}

static void test_26mp_benchmark_and_leak() {
    const int W = 6240, H = 4160; /* 26 MP */
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    FditToneCurveConfig cfg = make_scurve_cfg();

    /* Populate VRAM with a deterministic pattern via memcpy (sizeof-scaled). */
    std::vector<float> img(nfloat);
    uint32_t seed = 20260210u;
    fill_image(img, nfloat, seed, 0.0f, 1.0f);
    upload_f32(d_src, img);

    /* Warm-up once before any timing / leak assertions. */
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
          "26MP warm-up ok");
    CHECK_CUDA(cudaDeviceSynchronize());

    /* Latency benchmark: < 3 ms per frame. */
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    float best_ms = 1e9f;
    for (int i = 0; i < 5; ++i) {
        CHECK_CUDA(cudaEventRecord(t0));
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "26MP bench apply ok");
        CHECK_CUDA(cudaEventRecord(t1));
        CHECK_CUDA(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
        best_ms = std::min(best_ms, ms);
    }
    std::printf("[bench] 26MP tone curve best-of-5: %.3f ms\n", best_ms);
    CHECK(best_ms < 3.0f, "26MP latency %.3f ms < 3 ms", best_ms);
    cudaEventDestroy(t0); cudaEventDestroy(t1);

    /* 3-cycle VRAM leak check: delta must be exactly 0 after warm-up. */
    size_t free_before = 0, total = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total));
    for (int cycle = 0; cycle < 3; ++cycle) {
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "leak-cycle apply ok");
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    size_t free_after = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_after, &total));
    const long delta = (long)free_after - (long)free_before;
    std::printf("[leak] cudaMemGetInfo delta over 3 cycles: %ld bytes\n", delta);
    CHECK(delta == 0, "zero device allocation across repeated applies (delta=%ld)", delta);

    cudaFree(d_src); cudaFree(d_dst);
}

/* Master-only curve with DEFAULT RGB channels enabled must still apply the
 * master (master first, then per-channel own curves), never skip it. */
static void test_master_only_with_default_rgb() {
    const int W = 32, H = 16;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    FditToneCurveConfig cfg{};
    fdit_tone_curve_default_config(&cfg); /* red/green/blue stay default-enabled identity */
    const float xs[5] = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f };
    const float ys[5] = { 0.0f, 0.15f, 0.5f, 0.85f, 1.0f };
    cfg.master.num_knots = 5; cfg.master.enabled = 1;
    for (int i = 0; i < 5; ++i) { cfg.master.x[i] = xs[i]; cfg.master.y[i] = ys[i]; }

    std::vector<float> img(nfloat);
    for (size_t p = 0; p < npix; ++p) {
        const float v = (float)p / (float)(npix - 1);
        img[p * 3] = v; img[p * 3 + 1] = v; img[p * 3 + 2] = v;
    }
    upload_f32(d_src, img);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
          "master-only apply ok");
    std::vector<float> got(nfloat);
    download_f32(got, d_dst, nfloat);

    CpuRefCache rc; ref_fill_cache(cfg, rc);
    bool match = true, changed = false;
    for (size_t p = 0; p < npix; ++p) {
        float exp3[3];
        cpu_apply_pixel(&img[p * 3], nullptr, nullptr, exp3, cfg, rc);
        for (int c = 0; c < 3; ++c) {
            if (std::fabs(got[p * 3 + c] - exp3[c]) > 2e-4f) match = false;
            if (std::fabs(got[p * 3 + c] - img[p * 3 + c]) > 1e-6f) changed = true;
        }
    }
    CHECK(match, "master-only output matches FP64 CPU reference (master not skipped)");
    CHECK(changed, "master curve visibly applied despite default-enabled RGB channels");

    cudaFree(d_src); cudaFree(d_dst);
}

/* preserve_chroma toe region: no step cliff at Y_TOE and lifted blacks kept
 * finite; also covers sRGB-domain chroma parity against the FP64 reference. */
static void test_chroma_toe_and_lifted_black() {
    const int W = 8, H = 4;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    for (int lin = 1; lin >= 0; --lin) {
        FditToneCurveConfig cfg{};
        fdit_tone_curve_default_config(&cfg);
        cfg.preserve_chroma = 1;
        cfg.input_is_linear = lin;
        /* Lifted-black master: y[0] = 0.15 > 0. */
        cfg.master.num_knots = 3;
        cfg.master.x[0] = 0.0f; cfg.master.x[1] = 0.5f; cfg.master.x[2] = 1.0f;
        cfg.master.y[0] = 0.15f; cfg.master.y[1] = 0.55f; cfg.master.y[2] = 1.0f;
        cfg.master.enabled = 1;

        std::vector<float> img(nfloat);
        const float vals[4] = { 0.0f, 0.049f, 0.051f, 0.5f };
        for (size_t p = 0; p < npix; ++p) {
            const float v = vals[p % 4];
            img[p * 3] = v; img[p * 3 + 1] = v * 0.8f; img[p * 3 + 2] = v * 1.1f > 1.0f ? 1.0f : v * 1.1f;
        }
        upload_f32(d_src, img);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "chroma toe apply ok lin=%d", lin);
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);

        CpuRefCache rc; ref_fill_cache(cfg, rc);
        bool clean = true, match = true;
        for (size_t p = 0; p < npix; ++p) {
            float exp3[3];
            cpu_apply_pixel(&img[p * 3], nullptr, nullptr, exp3, cfg, rc);
            for (int c = 0; c < 3; ++c) {
                const float g = got[p * 3 + c];
                if (std::isnan(g) || !std::isfinite(g) || g < 0.0f || g > 1.0f) clean = false;
                if (std::fabs(g - exp3[c]) > 2e-4f) match = false;
            }
        }
        CHECK(clean, "chroma toe outputs finite in [0,1] lin=%d", lin);
        CHECK(match, "chroma toe matches FP64 CPU reference lin=%d", lin);

        if (lin == 1) {
            /* Lifted black preserved at Y=0: gray pixel maps to ~y[0]=0.15. */
            const float out_black = got[0];
            CHECK(std::fabs(out_black - 0.15f) < 2e-3f, "lifted black preserved: out=%.4f", out_black);
            /* No step cliff across Y_TOE: gray-ish neighbors stay close. */
            const float d_cliff = std::fabs(got[3] - got[6]); /* pixels v=0.049 vs v=0.051 */
            CHECK(d_cliff < 0.02f, "no step cliff at Y_TOE: delta=%.4f", d_cliff);
        }
    }

    cudaFree(d_src); cudaFree(d_dst);
}

/* Byte-range partial overlap guards (wrap-safe): dst partially overlapping
 * src / mask / protect is rejected even when pointers are not exactly equal. */
static void test_partial_overlap_ranges() {
    const int W = 8, H = 4;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float* d_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_buf, (nfloat + npix) * sizeof(float)));

    const FditToneCurveConfig cfg = make_scurve_cfg();
    float* d_src = d_buf;

    /* dst offset INTO src range (partial overlap, pointers differ) => -2 */
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_buf + 3, W, H, &cfg, 0) == -2,
          "partial dst/src overlap rejected");
    /* exact dst==src still allowed */
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_src, W, H, &cfg, 0) == 0,
          "exact dst==src still accepted");

    /* dst partially overlapping the mask plane => -2 */
    const float* d_mask = d_buf + nfloat;
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, nullptr, (float*)(d_mask + 1), W, H, &cfg, 0) == -2,
          "partial dst/mask overlap rejected");
    /* dst partially overlapping the protect plane => -2 */
    const float* d_prot = d_buf + nfloat; /* same storage reused as protect plane */
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, d_prot, (float*)(d_prot + 1), W, H, &cfg, 0) == -2,
          "partial dst/protect overlap rejected");

    cudaFree(d_buf);
}

} // namespace

int main() {
    test_struct_sizes_and_defaults();
    test_error_codes();
    test_master_only_with_default_rgb();
    test_chroma_toe_and_lifted_black();
    test_partial_overlap_ranges();
    test_monotonicity_and_parity();
    test_zero_ulp_and_sanitization();
    test_cuda_graph_replay();
    test_26mp_benchmark_and_leak();
    std::printf("\n== fdit_tone_curve tests: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
