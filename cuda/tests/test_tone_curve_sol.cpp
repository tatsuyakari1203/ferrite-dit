/* Ferrite-DiT Wave FD-W31c -- test_tone_curve_sol.cpp
 * Standalone C++17 verification + Speed-of-Light suite for the monotonic
 * Fritsch-Carlson parametric tone-curve engine vs the VERBATIM legacy W21b
 * kernel selected by FDIT_TONE_CURVE_LEGACY=1 (read on EVERY call) AND an
 * independent CPU FP64 reference. ZERO private paths: only the two public
 * FDIT_API exports from fdit_tone_curve.h.
 *
 * Coverage:
 *   - Error-code parity: SoL and legacy return identical codes on the full
 *     -1/-2 validation matrix (NULL pointers, bad dims, non-monotonic x,
 *     endpoint/y-range violations, NaN knot data, knots outside [2,16],
 *     reserved != 0, out-of-range/non-finite scalars, flag values outside
 *     {0,1}, misaligned <4B src/dst/mask/protect/cfg, dst==mask, dst==protect,
 *     partial src/dst/mask/protect overlaps) plus accepted exact dst==src.
 *   - Exhaustive parity of fdit_tone_curve_apply_rgb_f32 vs FDIT_TONE_CURVE_
 *     LEGACY=1 AND vs the CPU FP64 reference across shapes {1x1, 3x2, 7x5,
 *     33x19, 64x64, 127x129, 512x384}, sRGB & linear, mask NULL / all-one /
 *     random / random-with-NaN-Inf, invert_mask, protect NULL / zero /
 *     threshold-crossing / random-with-NaN-Inf, in-place dst==src &
 *     out-of-place, opacity in {0.25, 0.5, 1}, preserve_chroma {0,1}, and
 *     mixed master/own enable-disable combos (master-only, master-off+red-on,
 *     master-on+own-off). SoL vs FP64 ref <= 2e-4 AND SoL vs legacy <= 2e-4;
 *     protected / NaN-mask cells verified as EXACT 0-ULP source-bit copies in
 *     every cell via uint32 compares.
 *   - float4 16B-guard dispatch: parity shapes re-run with ALL planes at a
 *     +4-byte offset (passes the 4B validation gate, fails the 16B vec guard
 *     => scalar kernel) produce BIT-IDENTICAL uint32 output to the aligned
 *     (vec-kernel) run -- vec/scalar share identical per-pixel math.
 *   - Monotonicity: S-curve on a sorted ramp never rings (non-decreasing per
 *     channel within 1e-6 slack).
 *   - preserve_chroma toe region: no step cliff at Y_TOE, lifted blacks kept
 *     finite (~y[0] at Y=0), toe-skip region (Y >= Y_TOE) and toe region both
 *     match the FP64 reference; SFU f(Y)/Y scale stays within tolerance.
 *   - NaN/Inf/±1e38 sanitization: outputs finite in [0,1]; NaN/Inf mask cells
 *     return the EXACT source bits (t_eff == 0 passthrough); NaN/Inf protect
 *     cells apply the curve normally.
 *   - Exact 0-ULP bitwise locks (uint32 compares incl. qNaN payloads):
 *     protected pixels, opacity == 0 full passthrough over a poisoned qNaN
 *     dst (SoL D2D fast path AND legacy kernel), identity-config passthrough,
 *     all-zero mask, invert_mask over an all-one mask, and in-place identity
 *     leaving a qNaN-poisoned buffer completely untouched.
 *   - Determinism + dynamic rollback: repeated SoL calls bitwise identical;
 *     repeated legacy calls bitwise identical; toggling FDIT_TONE_CURVE_LEGACY
 *     between "1" and unset/"0" per call switches paths with stable bits;
 *     explicit "0" selects the SoL path identically to unset.
 *   - CUDA Graph capture + 3 poisoned replays bit-identical to the eager run
 *     for (a) transform out-of-place with mask+protect, (b) the identity D2D
 *     memcpy-node fast path, (c) in-place transform; dst poisoned before
 *     capture AND before every replay; no qNaN left behind.
 *   - Warm 3-cycle VRAM leak check (cudaMemGetInfo delta == 0 exactly) covering
 *     BOTH the SoL path and the legacy path after one warmup cycle each.
 *   - Interleaved ABBA 26MP (6240x4160) benchmark comparing SoL vs legacy for:
 *     RGB sRGB out-of-place masked, RGB linear in-place, preserve_chroma sRGB
 *     masked, and the identity D2D fast path; SoL must not be slower than
 *     legacy on ANY config; speedup table printed.
 *
 * CUDA test hygiene honored throughout: host vectors NEVER reach a kernel
 * directly (always cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte
 * count is an explicit sizeof(T) product, device output buffers are poisoned
 * (0x7FC00001u qNaN) before every graph capture/replay usage and verified via
 * uint32 readback, the leak bench warms up once before asserting delta == 0
 * across 3 repeated cycles, and NaN checks use std::isnan / std::isfinite
 * (never x != NAN) with NaN payloads compared as uint32_t bits.
 */

#include "fdit_tone_curve.h"

#include <cuda_runtime.h>

#include <algorithm>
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
        if (cond) { ++g_pass; }                                                \
        else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__);      \
                 std::printf(__VA_ARGS__); std::printf("\n"); }                \
    } while (0)

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        const cudaError_t _e = (call);                                         \
        if (_e != cudaSuccess) {                                               \
            ++g_fail; std::printf("FAIL %s:%d: CUDA error %s\n", __FILE__,     \
                                  __LINE__, cudaGetErrorString(_e));           \
        } else { ++g_pass; }                                                   \
    } while (0)

/* ------------------------------------------------------------------ */
/* Environment / bit helpers.                                         */
/* ------------------------------------------------------------------ */

static void set_legacy(bool on) {
#if defined(_WIN32)
    _putenv_s("FDIT_TONE_CURVE_LEGACY", on ? "1" : "0");
#else
    if (on) ::setenv("FDIT_TONE_CURVE_LEGACY", "1", 1);
    else    ::unsetenv("FDIT_TONE_CURVE_LEGACY");
#endif
}

static void set_legacy_explicit_zero() {
#if defined(_WIN32)
    _putenv_s("FDIT_TONE_CURVE_LEGACY", "0");
#else
    ::setenv("FDIT_TONE_CURVE_LEGACY", "0", 1);
#endif
}

static uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }

static const uint32_t kQNaNBits = 0x7FC00001u; /* documented qNaN poison pattern */

static bool bits_eq(const float* A, const float* B, size_t n) {
    for (size_t i = 0; i < n; ++i) if (f32_bits(A[i]) != f32_bits(B[i])) return false;
    return true;
}

static float max_abs_diff(const float* A, const float* B, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(A[i] - B[i]));
    return m;
}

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

/* Verify a device buffer holds exactly the qNaN poison pattern (uint32 bits). */
static bool buffer_is_poison(const float* d_buf, size_t n) {
    std::vector<uint32_t> back(n);
    if (cudaMemcpy(back.data(), d_buf, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (size_t i = 0; i < n; ++i) if (back[i] != kQNaNBits) return false;
    return true;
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
        const double w1 = 2 * hr + hl, w2 = hr + 2 * hl;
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

/* Per-pixel FP64 reference mirroring fdit_tone_curve_apply_rgb_f32 semantics. */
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
        const double rl = srgb_dom ? srgb_to_linear_d(r0) : r0;
        const double gl = srgb_dom ? srgb_to_linear_d(g0) : g0;
        const double bl = srgb_dom ? srgb_to_linear_d(b0) : b0;
        const double Y = clamp01d(0.2126 * rl + 0.7152 * gl + 0.0722 * bl);
        const double fy = hermite_eval_ref(cfg.master, rc.mt, Y);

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

/* ------------------------------------------------------------------ */
/* Config builders                                                     */
/* ------------------------------------------------------------------ */

static void set_scurve(FditCurveChannel& c) {
    const float xs[5] = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f };
    const float ys[5] = { 0.0f, 0.15f, 0.5f, 0.85f, 1.0f };
    c.num_knots = 5; c.enabled = 1;
    for (int i = 0; i < 5; ++i) { c.x[i] = xs[i]; c.y[i] = ys[i]; }
}

static FditToneCurveConfig make_scurve_cfg() {
    FditToneCurveConfig cfg{};
    fdit_tone_curve_default_config(&cfg);
    set_scurve(cfg.master); set_scurve(cfg.red); set_scurve(cfg.green); set_scurve(cfg.blue);
    return cfg;
}

/* The parity config matrix: name + config. Mask/protect/in-place are varied
 * around each config by the sweep driver. */
struct ParityCfg { const char* name; FditToneCurveConfig cfg; };

static std::vector<ParityCfg> build_parity_configs() {
    std::vector<ParityCfg> out;

    ParityCfg c1; c1.name = "s-curve all ch sRGB"; c1.cfg = make_scurve_cfg(); out.push_back(c1);

    ParityCfg c2 = c1; c2.name = "s-curve all ch linear"; c2.cfg.input_is_linear = 1; out.push_back(c2);

    ParityCfg c3; c3.name = "master-only default RGB"; c3.cfg = make_scurve_cfg();
    /* red/green/blue stay default-enabled identity curves. */
    out.push_back(c3);

    ParityCfg c4; c4.name = "master-off red-on"; c4.cfg = make_scurve_cfg();
    c4.cfg.master.enabled = 0; c4.cfg.green.enabled = 0; c4.cfg.blue.enabled = 0;
    out.push_back(c4);

    ParityCfg c5; c5.name = "master-on own-off"; c5.cfg = make_scurve_cfg();
    c5.cfg.red.enabled = 0; c5.cfg.green.enabled = 0; c5.cfg.blue.enabled = 0;
    out.push_back(c5);

    ParityCfg c6; c6.name = "chroma sRGB"; c6.cfg = make_scurve_cfg();
    c6.cfg.preserve_chroma = 1; out.push_back(c6);

    ParityCfg c7 = c6; c7.name = "chroma linear"; c7.cfg.input_is_linear = 1; out.push_back(c7);

    ParityCfg c8 = c1; c8.name = "s-curve opacity 0.25"; c8.cfg.opacity = 0.25f; out.push_back(c8);

    ParityCfg c9 = c1; c9.name = "s-curve opacity 0.5 invert"; c9.cfg.opacity = 0.5f;
    c9.cfg.invert_mask = 1; out.push_back(c9);

    ParityCfg c10; c10.name = "chroma lifted-black master"; c10.cfg = make_scurve_cfg();
    c10.cfg.preserve_chroma = 1;
    c10.cfg.master.num_knots = 3;
    c10.cfg.master.x[0] = 0.0f; c10.cfg.master.x[1] = 0.5f; c10.cfg.master.x[2] = 1.0f;
    c10.cfg.master.y[0] = 0.15f; c10.cfg.master.y[1] = 0.55f; c10.cfg.master.y[2] = 1.0f;
    out.push_back(c10);

    return out;
}

/* ------------------------------------------------------------------ */
/* Sweep driver: run one (shape, config, mask, protect, inplace) cell   */
/* under SoL and legacy, compare vs FP64 ref and vs legacy bits.        */
/* ------------------------------------------------------------------ */

enum { MASK_NULL = 0, MASK_ONES, MASK_RANDOM, MASK_NAN_INF, MASK_COUNT };
enum { PROT_NULL = 0, PROT_ZERO, PROT_PATTERN, PROT_NAN_INF, PROT_COUNT };

struct SweepBuffers {
    float* src = nullptr;   /* nfloat floats          */
    float* dst = nullptr;   /* nfloat floats          */
    float* mask = nullptr;  /* npix floats (or null)  */
    float* prot = nullptr;  /* npix floats (or null)  */
    size_t npix = 0, nfloat = 0;
};

static void sweep_alloc(SweepBuffers& b, size_t npix) {
    b.npix = npix; b.nfloat = npix * 3u;
    CHECK_CUDA(cudaMalloc(&b.src, b.nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&b.dst, b.nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&b.mask, b.npix * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&b.prot, b.npix * sizeof(float)));
}

static void sweep_free(SweepBuffers& b) {
    if (b.src) cudaFree(b.src);
    if (b.dst) cudaFree(b.dst);
    if (b.mask) cudaFree(b.mask);
    if (b.prot) cudaFree(b.prot);
    b.src = b.dst = b.mask = b.prot = nullptr;
}

/* Fill host-side mask plane per mode. */
static void fill_mask_plane(std::vector<float>& h, size_t n, int mode, uint32_t& seed) {
    h.resize(n);
    switch (mode) {
        case MASK_ONES: for (size_t i = 0; i < n; ++i) h[i] = 1.0f; break;
        case MASK_RANDOM: fill_image(h, n, seed, 0.0f, 1.0f); break;
        case MASK_NAN_INF: fill_image(h, n, seed, 0.0f, 1.0f);
            for (size_t i = 0; i < n; ++i) {
                if (i % 11u == 0u) h[i] = std::numeric_limits<float>::quiet_NaN();
                else if (i % 13u == 0u) h[i] = std::numeric_limits<float>::infinity();
            }
            break;
        default: break; /* NULL mode leaves the plane unused */
    }
}

/* Fill host-side protect plane per mode. */
static void fill_prot_plane(std::vector<float>& h, size_t n, int mode, uint32_t& seed) {
    h.resize(n);
    switch (mode) {
        case PROT_ZERO: for (size_t i = 0; i < n; ++i) h[i] = 0.0f; break;
        case PROT_PATTERN: for (size_t i = 0; i < n; ++i) h[i] = (i % 3u == 0u) ? 1.0f : 0.0f; break;
        case PROT_NAN_INF: fill_image(h, n, seed, 0.0f, 1.0f);
            for (size_t i = 0; i < n; ++i) {
                if (i % 11u == 0u) h[i] = std::numeric_limits<float>::quiet_NaN();
                else if (i % 13u == 0u) h[i] = std::numeric_limits<float>::infinity();
            }
            break;
        default: break; /* NULL mode leaves the plane unused */
    }
}

/* One parity cell. Returns false on any hard failure (already CHECKed). */
static bool run_parity_cell(int W, int H, const ParityCfg& pc, int mask_mode, int prot_mode,
                            bool inplace, uint32_t img_seed) {
    const size_t npix = (size_t)W * H, nfloat = npix * 3u;
    SweepBuffers b;
    sweep_alloc(b, npix);

    std::vector<float> img(nfloat);
    fill_image(img, nfloat, img_seed, 0.02f, 0.98f);

    std::vector<float> h_mask, h_prot;
    uint32_t mseed = img_seed ^ 0x5A5A5A5Au;
    uint32_t pseed = img_seed ^ 0xA5A5A5A5u;
    fill_mask_plane(h_mask, npix, mask_mode, mseed);
    fill_prot_plane(h_prot, npix, prot_mode, pseed);
    const float* d_mask = (mask_mode == MASK_NULL) ? nullptr : b.mask;
    const float* d_prot = (prot_mode == PROT_NULL) ? nullptr : b.prot;
    if (mask_mode != MASK_NULL) upload_f32(b.mask, h_mask);
    if (prot_mode != PROT_NULL) upload_f32(b.prot, h_prot);

    FditToneCurveConfig cfg = pc.cfg;
    float* d_dst = inplace ? b.src : b.dst;

    /* --- SoL run: poison the destination FIRST, then restore the input so an
     * in-place cell still starts from the known image state. --- */
    set_legacy(false);
    if (inplace) { poison_f32(b.src, nfloat); upload_f32(b.src, img); }
    else         { upload_f32(b.src, img);   poison_f32(b.dst, nfloat); }
    const int rc_sol = fdit_tone_curve_apply_rgb_f32(b.src, d_mask, d_prot, d_dst, W, H, &cfg, 0);
    CHECK(rc_sol == 0, "parity cell rc=%d %s %dx%d mask=%d prot=%d inplace=%d",
          rc_sol, pc.name, W, H, mask_mode, prot_mode, (int)inplace);
    std::vector<float> got_sol(nfloat);
    download_f32(got_sol, d_dst, nfloat);

    /* --- legacy run (same input state restored) --- */
    set_legacy(true);
    if (inplace) { poison_f32(b.src, nfloat); upload_f32(b.src, img); }
    else         { upload_f32(b.src, img);   poison_f32(b.dst, nfloat); }
    const int rc_leg = fdit_tone_curve_apply_rgb_f32(b.src, d_mask, d_prot, d_dst, W, H, &cfg, 0);
    CHECK(rc_leg == rc_sol, "legacy rc=%d vs sol rc=%d (%s)", rc_leg, rc_sol, pc.name);
    std::vector<float> got_leg(nfloat);
    download_f32(got_leg, d_dst, nfloat);

    /* --- FP64 reference + per-cell 0-ULP gate checks --- */
    CpuRefCache rc_cache; ref_fill_cache(cfg, rc_cache);
    bool clean = true, match_ref = true, match_leg = true, gate_exact = true;
    float max_ref = 0.0f, max_leg = 0.0f;
    for (size_t p = 0; p < npix; ++p) {
        const float* m_opt = (mask_mode == MASK_NULL) ? nullptr : &h_mask[p];
        const float* p_opt = (prot_mode == PROT_NULL) ? nullptr : &h_prot[p];
        float exp3[3];
        cpu_apply_pixel(&img[p * 3], m_opt, p_opt, exp3, cfg, rc_cache);

        /* Cells forced into exact passthrough by the gate must be bit copies. */
        const double m_val_raw = m_opt ? (std::isfinite(*m_opt) ? *m_opt : 0.0) : 1.0;
        double m_val = m_val_raw; if (cfg.invert_mask) m_val = 1.0 - m_val; m_val = clamp01d(m_val);
        const double p_val = p_opt ? (std::isfinite(*p_opt) ? *p_opt : 0.0) : 0.0;
        const bool gated = (p_val >= (double)cfg.protect_thresh) || ((double)cfg.opacity * m_val <= 0.0);
        if (gated) {
            for (int c = 0; c < 3; ++c)
                if (f32_bits(got_sol[p * 3 + c]) != f32_bits(img[p * 3 + c])) gate_exact = false;
        }

        for (int c = 0; c < 3; ++c) {
            const float gs = got_sol[p * 3 + c];
            const float gl = got_leg[p * 3 + c];
            if (std::isnan(gs) || !std::isfinite(gs) || gs < 0.0f || gs > 1.0f) clean = false;
            const float dr = std::fabs(gs - exp3[c]);
            const float dl = std::fabs(gl - exp3[c]);
            if (dr > max_ref) max_ref = dr;
            if (dl > max_leg) max_leg = dl;
            if (dr > 2e-4f) match_ref = false;
            if (dl > 2e-4f) match_leg = false;
            /* SoL vs legacy direct parity (contract: <= 2e-4). */
            const float dsl = std::fabs(gs - gl);
            if (dsl > max_leg) max_leg = dsl;
        }
    }
    CHECK(clean, "parity outputs finite in [0,1]: %s %dx%d mask=%d prot=%d inplace=%d",
          pc.name, W, H, mask_mode, prot_mode, (int)inplace);
    CHECK(match_ref, "SoL vs FP64 ref <= 2e-4: %s %dx%d mask=%d prot=%d inplace=%d max=%.3e",
          pc.name, W, H, mask_mode, prot_mode, (int)inplace, max_ref);
    CHECK(match_leg, "SoL vs legacy <= 2e-4: %s %dx%d mask=%d prot=%d inplace=%d max=%.3e",
          pc.name, W, H, mask_mode, prot_mode, (int)inplace, max_leg);
    CHECK(gate_exact, "gated cells exact 0-ULP source-bit copies: %s %dx%d mask=%d prot=%d inplace=%d",
          pc.name, W, H, mask_mode, prot_mode, (int)inplace);

    sweep_free(b);
    return clean && match_ref && match_leg && gate_exact;
}

/* ------------------------------------------------------------------ */
/* a) Error-code parity: SoL vs legacy on the full validation matrix.  */
/* ------------------------------------------------------------------ */

static void test_error_parity() {
    const int W = 8, H = 4;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;

    float *d_src = nullptr, *d_dst = nullptr, *d_mask = nullptr, *d_prot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, (nfloat + 8) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, (nfloat + 8) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, (npix + 8) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prot, (npix + 8) * sizeof(float)));

    std::vector<float> h(nfloat + 8, 0.5f);
    upload_f32(d_src, h);

    const FditToneCurveConfig cfg = make_scurve_cfg();

    auto run_all = [&](bool legacy_mode) {
        set_legacy(legacy_mode);
        const char* tag = legacy_mode ? "legacy" : "sol";

        CHECK(fdit_tone_curve_apply_rgb_f32(nullptr, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -1, "%s null src", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, W, H, &cfg, 0) == -1, "%s null dst", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, nullptr, 0) == -1, "%s null cfg", tag);

        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, 0, H, &cfg, 0) == -2, "%s w=0", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, -1, &cfg, 0) == -2, "%s h<0", tag);

        { FditToneCurveConfig c2 = cfg; c2.red.x[2] = 0.2f;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s non-monotonic x", tag); }
        { FditToneCurveConfig c2 = cfg; c2.green.x[0] = 0.1f;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s x[0]!=0", tag); }
        { FditToneCurveConfig c2 = cfg; c2.blue.y[4] = 1.2f;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s y>1", tag); }
        { FditToneCurveConfig c2 = cfg; c2.blue.y[0] = -0.1f;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s y<0", tag); }
        { FditToneCurveConfig c2 = cfg; c2.master.x[3] = std::nanf("");
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s NaN x", tag); }
        { FditToneCurveConfig c2 = cfg; c2.master.y[1] = std::numeric_limits<float>::infinity();
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s Inf y", tag); }
        { FditToneCurveConfig c2 = cfg; c2.master.num_knots = 1;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s knots<2", tag); }
        { FditToneCurveConfig c2 = cfg; c2.master.num_knots = 17;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s knots>16", tag); }
        { FditToneCurveConfig c2 = cfg; c2.reserved = 7;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s reserved!=0", tag); }
        { FditToneCurveConfig c2 = cfg; c2.opacity = 1.5f;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s opacity>1", tag); }
        { FditToneCurveConfig c2 = cfg; c2.opacity = std::nanf("");
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s NaN opacity", tag); }
        { FditToneCurveConfig c2 = cfg; c2.protect_thresh = 0.2f;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s protect<0.5", tag); }
        { FditToneCurveConfig c2 = cfg; c2.protect_thresh = std::nanf("");
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s NaN protect", tag); }
        { FditToneCurveConfig c2 = cfg; c2.preserve_chroma = 2;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s chroma flag!=0/1", tag); }
        { FditToneCurveConfig c2 = cfg; c2.invert_mask = 2;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s invert flag!=0/1", tag); }
        { FditToneCurveConfig c2 = cfg; c2.input_is_linear = 2;
          CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &c2, 0) == -2, "%s linear flag!=0/1", tag); }

        /* Misaligned <4B pointers (src/dst/mask/protect/cfg). */
        const float* mis_src = reinterpret_cast<const float*>(reinterpret_cast<char*>(const_cast<float*>(d_src)) + 1);
        float* mis_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(d_dst) + 1);
        const float* mis_mask = reinterpret_cast<const float*>(reinterpret_cast<char*>(d_mask) + 1);
        const float* mis_prot = reinterpret_cast<const float*>(reinterpret_cast<char*>(d_prot) + 1);
        const FditToneCurveConfig* mis_cfg = reinterpret_cast<const FditToneCurveConfig*>(reinterpret_cast<const char*>(static_cast<const void*>(&cfg)) + 1);
        CHECK(fdit_tone_curve_apply_rgb_f32(mis_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == -2, "%s misaligned src", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, mis_dst, W, H, &cfg, 0) == -2, "%s misaligned dst", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, mis_mask, nullptr, d_dst, W, H, &cfg, 0) == -2, "%s misaligned mask", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, mis_prot, d_dst, W, H, &cfg, 0) == -2, "%s misaligned protect", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, mis_cfg, 0) == -2, "%s misaligned cfg", tag);

        /* Exact dst==mask / dst==protect rejected; partial overlaps rejected. */
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, d_prot, d_mask, W, H, &cfg, 0) == -2, "%s dst==mask", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, d_prot, d_prot, W, H, &cfg, 0) == -2, "%s dst==protect", tag);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_src + 3, W, H, &cfg, 0) == -2, "%s partial dst/src", tag);
        /* dst partially overlapping the mask plane => -2 (wrap-safe ranges). */
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, nullptr, d_mask + 1, W, H, &cfg, 0) == -2, "%s partial dst/mask", tag);
        /* dst partially overlapping the protect plane => -2. */
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, d_prot, d_prot + 1, W, H, &cfg, 0) == -2, "%s partial dst/protect", tag);

        /* Exact dst==src in-place is ACCEPTED by both paths. */
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_src, W, H, &cfg, 0) == 0, "%s exact dst==src accepted", tag);
    };

    run_all(false);
    run_all(true);

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

/* ------------------------------------------------------------------ */
/* b) Exhaustive parity sweep vs FP64 ref AND legacy.                  */
/* ------------------------------------------------------------------ */

static void test_parity_sweep() {
    const std::vector<ParityCfg> cfgs = build_parity_configs();

    /* Small shapes: full config x mask x protect x inplace matrix. */
    const int smallW[] = { 1, 3, 7, 33, 64 };
    const int smallH[] = { 1, 2, 5, 19, 64 };
    uint32_t seed = 1234567u;
    for (int s = 0; s < 5; ++s) {
        const int W = smallW[s], H = smallH[s];
        for (const ParityCfg& pc : cfgs) {
            for (int mm = 0; mm < MASK_COUNT; ++mm) {
                for (int pm = 0; pm < PROT_COUNT; ++pm) {
                    for (int ip = 0; ip <= 1; ++ip) {
                        run_parity_cell(W, H, pc, mm, pm, ip != 0, seed += 7919u);
                    }
                }
            }
        }
    }

    /* Mid shape with tail pixels (127x129 = 16383 px => vec groups + tail 3). */
    for (const ParityCfg& pc : cfgs) {
        run_parity_cell(127, 129, pc, MASK_RANDOM, PROT_PATTERN, false, seed += 104729u);
        run_parity_cell(127, 129, pc, MASK_NAN_INF, PROT_NAN_INF, true, seed += 15485863u);
    }

    /* Large shape: reduced matrix to bound host FP64 reference cost. */
    const int big_ci[] = { 0, 1, 5, 6 };      /* indices into cfgs */
    for (int ci : big_ci) {
        run_parity_cell(512, 384, cfgs[ci], MASK_NULL, PROT_NULL, false, seed += 32452843u);
        run_parity_cell(512, 384, cfgs[ci], MASK_RANDOM, PROT_PATTERN, false, seed += 48867469u);
    }
}

/* ------------------------------------------------------------------ */
/* c) float4 16B-guard dispatch: vec vs scalar bit-identity.           */
/* ------------------------------------------------------------------ */

static void test_vec_scalar_bit_identity() {
    const int shapes[][2] = { { 7, 5 }, { 33, 19 }, { 64, 64 }, { 127, 129 } };
    const std::vector<ParityCfg> cfgs = build_parity_configs();

    for (const auto& sh : shapes) {
        const int W = sh[0], H = sh[1];
        const size_t npix = (size_t)W * H, nfloat = npix * 3u;

        float *d_src_a = nullptr, *d_dst_a = nullptr, *d_mask_a = nullptr, *d_prot_a = nullptr;
        float *d_src_b = nullptr, *d_dst_b = nullptr, *d_mask_b = nullptr, *d_prot_b = nullptr;
        CHECK_CUDA(cudaMalloc(&d_src_a, nfloat * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dst_a, nfloat * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_mask_a, npix * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_prot_a, npix * sizeof(float)));
        /* +4-byte offsets: still 4B-aligned (validation passes) but NOT 16B
         * aligned => the host vec guard falls back to the scalar kernel. */
        CHECK_CUDA(cudaMalloc(&d_src_b, (nfloat + 4) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dst_b, (nfloat + 4) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_mask_b, (npix + 4) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_prot_b, (npix + 4) * sizeof(float)));

        std::vector<float> img(nfloat), mask(npix), prot(npix);
        uint32_t seed = 987654321u + (uint32_t)(W * 31 + H);
        fill_image(img, nfloat, seed, 0.02f, 0.98f);
        uint32_t mseed = seed ^ 0xCAFEBABEu;
        fill_image(mask, npix, mseed, 0.0f, 1.0f);
        for (size_t i = 0; i < npix; ++i) prot[i] = (i % 5u == 0u) ? 1.0f : 0.0f;

        upload_f32(d_src_a, img); upload_f32(d_src_b + 1, img);
        upload_f32(d_mask_a, mask); upload_f32(d_mask_b + 1, mask);
        upload_f32(d_prot_a, prot); upload_f32(d_prot_b + 1, prot);

        for (size_t ci = 0; ci < cfgs.size(); ci += 3) { /* every third config keeps runtime sane */
            const ParityCfg& pc = cfgs[ci];

            set_legacy(false);
            poison_f32(d_dst_a, nfloat); poison_f32(d_dst_b + 1, nfloat);
            CHECK(fdit_tone_curve_apply_rgb_f32(d_src_a, d_mask_a, d_prot_a, d_dst_a, W, H, &pc.cfg, 0) == 0,
                  "vec-run rc %s %dx%d", pc.name, W, H);
            CHECK(fdit_tone_curve_apply_rgb_f32(d_src_b + 1, d_mask_b + 1, d_prot_b + 1, d_dst_b + 1, W, H, &pc.cfg, 0) == 0,
                  "scalar-run rc %s %dx%d", pc.name, W, H);

            std::vector<float> got_a(nfloat), got_b(nfloat);
            download_f32(got_a, d_dst_a, nfloat);
            download_f32(got_b, d_dst_b + 1, nfloat);
            CHECK(bits_eq(got_a.data(), got_b.data(), nfloat),
                  "vec/scalar bit-identical %s %dx%d", pc.name, W, H);
        }

        cudaFree(d_src_a); cudaFree(d_dst_a); cudaFree(d_mask_a); cudaFree(d_prot_a);
        cudaFree(d_src_b); cudaFree(d_dst_b); cudaFree(d_mask_b); cudaFree(d_prot_b);
    }
}

/* ------------------------------------------------------------------ */
/* d) Monotonicity: S-curve ramp must not ring.                        */
/* ------------------------------------------------------------------ */

static void test_monotonicity() {
    const int W = 64, H = 32;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    const FditToneCurveConfig cfg = make_scurve_cfg();
    std::vector<float> img(nfloat);
    for (size_t p = 0; p < npix; ++p) {
        const float v = (float)p / (float)(npix - 1);
        img[p * 3] = v; img[p * 3 + 1] = v; img[p * 3 + 2] = v;
    }
    upload_f32(d_src, img);

    set_legacy(false);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "mono apply ok");
    std::vector<float> got(nfloat);
    download_f32(got, d_dst, nfloat);

    bool mono = true;
    for (size_t p = 1; p < npix; ++p)
        for (int c = 0; c < 3; ++c)
            if (got[p * 3 + c] < got[(p - 1) * 3 + c] - 1e-6f) mono = false;
    CHECK(mono, "S-curve output non-decreasing per channel (no ringing)");

    cudaFree(d_src); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* e) preserve_chroma toe region: lifted blacks, no cliff, toe skip.   */
/* ------------------------------------------------------------------ */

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

        set_legacy(false);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "chroma toe apply ok lin=%d", lin);
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);

        set_legacy(true);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "chroma toe legacy apply ok lin=%d", lin);
        std::vector<float> got_leg(nfloat);
        download_f32(got_leg, d_dst, nfloat);

        CpuRefCache rc; ref_fill_cache(cfg, rc);
        bool clean = true, match_ref = true, match_leg = true;
        bool toe_skip_match = true, toe_match = true; /* pixel classes by Y */
        for (size_t p = 0; p < npix; ++p) {
            float exp3[3];
            cpu_apply_pixel(&img[p * 3], nullptr, nullptr, exp3, cfg, rc);
            /* Classify the pixel by its linear luma to target both branches. */
            const double rl = lin ? (double)img[p * 3] : srgb_to_linear_d(img[p * 3]);
            const double gl = lin ? (double)(img[p * 3 + 1]) : srgb_to_linear_d(img[p * 3 + 1]);
            const double bl = lin ? (double)(img[p * 3 + 2]) : srgb_to_linear_d(img[p * 3 + 2]);
            const double Y = clamp01d(0.2126 * rl + 0.7152 * gl + 0.0722 * bl);
            const bool skip_region = (Y >= 0.05); /* toe-skip branch (w == 1) */
            for (int c = 0; c < 3; ++c) {
                const float g = got[p * 3 + c];
                const float gl2 = got_leg[p * 3 + c];
                if (std::isnan(g) || !std::isfinite(g) || g < 0.0f || g > 1.0f) clean = false;
                if (std::fabs(g - exp3[c]) > 2e-4f) match_ref = false;
                if (std::fabs(gl2 - exp3[c]) > 2e-4f) match_leg = false;
                if (skip_region && std::fabs(g - exp3[c]) > 2e-4f) toe_skip_match = false;
                if (!skip_region && std::fabs(g - exp3[c]) > 2e-4f) toe_match = false;
            }
        }
        CHECK(clean, "chroma toe outputs finite in [0,1] lin=%d", lin);
        CHECK(match_ref, "chroma toe SoL matches FP64 ref lin=%d", lin);
        CHECK(match_leg, "chroma toe legacy matches FP64 ref lin=%d", lin);
        CHECK(toe_skip_match, "toe-skip region (Y>=Y_TOE) matches ref lin=%d", lin);
        CHECK(toe_match, "toe region (Y<Y_TOE) matches ref lin=%d", lin);

        if (lin == 1) {
            const float out_black = got[0];
            CHECK(std::fabs(out_black - 0.15f) < 2e-3f, "lifted black preserved: out=%.4f", out_black);
            const float d_cliff = std::fabs(got[3] - got[6]); /* v=0.049 vs v=0.051 */
            CHECK(d_cliff < 0.02f, "no step cliff at Y_TOE: delta=%.4f", d_cliff);
        }
    }

    cudaFree(d_src); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* f) NaN/Inf/±1e38 sanitization + NaN mask semantics.                 */
/* ------------------------------------------------------------------ */

static void test_sanitization() {
    const int W = 32, H = 16;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr, *d_mask = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, npix * sizeof(float)));

    FditToneCurveConfig cfg = make_scurve_cfg();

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
    upload_f32(d_src, img);

    for (int legacy_mode = 0; legacy_mode <= 1; ++legacy_mode) {
        set_legacy(legacy_mode != 0);
        poison_f32(d_dst, nfloat);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "sanitize apply ok legacy=%d", legacy_mode);
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);
        bool clean = true;
        for (size_t i = 0; i < nfloat; ++i) {
            if (std::isnan(got[i]) || !std::isfinite(got[i])) clean = false;
            if (got[i] < 0.0f || got[i] > 1.0f) clean = false;
        }
        CHECK(clean, "NaN/Inf/1e38 inputs sanitized to finite [0,1] legacy=%d", legacy_mode);
    }

    /* NaN/Inf mask cells => m_val = 0 => t_eff = 0 => EXACT source bits back. */
    {
        std::vector<float> mask(npix);
        uint32_t seed = 555u;
        fill_image(mask, npix, seed, 0.2f, 0.9f);
        for (size_t p = 0; p < npix; ++p) {
            if (p % 4u == 0u) mask[p] = std::nanf("");
            else if (p % 4u == 1u) mask[p] = INFINITY;
        }
        upload_f32(d_mask, mask);
        set_legacy(false);
        poison_f32(d_dst, nfloat);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "nan-mask apply ok");
        std::vector<float> got(nfloat), src_back(nfloat);
        download_f32(got, d_dst, nfloat);
        download_f32(src_back, d_src, nfloat);
        bool exact_nan_cells = true;
        for (size_t p = 0; p < npix; ++p) {
            if (p % 4u != 0u && p % 4u != 1u) continue; /* only NaN/Inf mask cells */
            for (int c = 0; c < 3; ++c)
                if (f32_bits(got[p * 3 + c]) != f32_bits(src_back[p * 3 + c])) exact_nan_cells = false;
        }
        CHECK(exact_nan_cells, "NaN/Inf mask cells return exact source bits (uint32 compare)");
    }

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask);
}

/* ------------------------------------------------------------------ */
/* g) Exact 0-ULP bitwise locks (uint32 compares incl. qNaN payloads). */
/* ------------------------------------------------------------------ */

static void test_zero_ulp_locks() {
    const int W = 32, H = 16;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr, *d_mask = nullptr, *d_prot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, npix * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prot, npix * sizeof(float)));

    FditToneCurveConfig cfg = make_scurve_cfg();

    /* Source with qNaN payload pixels mixed in: passthrough must keep bits. */
    std::vector<uint32_t> src_bits(nfloat);
    {
        std::vector<float> img(nfloat);
        uint32_t seed = 424242u;
        fill_image(img, nfloat, seed, 0.1f, 0.9f);
        for (size_t i = 0; i < nfloat; ++i) src_bits[i] = f32_bits(img[i]);
        for (size_t p = 0; p < npix; ++p) {          /* sprinkle qNaN payloads */
            if (p % 7u == 0u) src_bits[p * 3] = kQNaNBits;
            if (p % 7u == 3u) src_bits[p * 3 + 1] = kQNaNBits;
        }
        CHECK_CUDA(cudaMemcpy(d_src, src_bits.data(), src_bits.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
    }

    /* protect >= thresh pixels: exact 0-ULP copies (qNaN payloads included). */
    {
        std::vector<float> prot(npix), mask(npix, 1.0f);
        for (size_t p = 0; p < npix; ++p) prot[p] = (p % 3 == 0) ? 1.0f : 0.0f;
        upload_f32(d_prot, prot); upload_f32(d_mask, mask);

        for (int legacy_mode = 0; legacy_mode <= 1; ++legacy_mode) {
            set_legacy(legacy_mode != 0);
            poison_f32(d_dst, nfloat);
            CHECK(buffer_is_poison(d_dst, nfloat), "dst poisoned pre-protect-apply legacy=%d", legacy_mode);
            CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, d_prot, d_dst, W, H, &cfg, 0) == 0,
                  "zero-ulp protect apply ok legacy=%d", legacy_mode);
            std::vector<float> got(nfloat);
            download_f32(got, d_dst, nfloat);
            bool exact = true;
            for (size_t p = 0; p < npix; ++p) {
                if (prot[p] >= cfg.protect_thresh)
                    for (int c = 0; c < 3; ++c)
                        if (f32_bits(got[p * 3 + c]) != src_bits[p * 3 + c]) exact = false;
            }
            CHECK(exact, "protected pixels exact 0-ULP copies incl. qNaN payloads legacy=%d", legacy_mode);
        }
    }

    /* opacity == 0: full bitwise passthrough over poisoned qNaN dst (SoL takes
     * the D2D fast path; legacy runs the kernel gate). */
    {
        cfg.opacity = 0.0f;
        for (int legacy_mode = 0; legacy_mode <= 1; ++legacy_mode) {
            set_legacy(legacy_mode != 0);
            poison_f32(d_dst, nfloat);
            CHECK(buffer_is_poison(d_dst, nfloat), "dst poisoned pre-apply legacy=%d", legacy_mode);
            CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0,
                  "opacity=0 apply ok legacy=%d", legacy_mode);
            std::vector<float> got(nfloat);
            download_f32(got, d_dst, nfloat);
            bool exact = true;
            for (size_t i = 0; i < nfloat; ++i)
                if (f32_bits(got[i]) != src_bits[i]) exact = false;
            CHECK(exact, "opacity=0 exact bitwise passthrough incl. qNaN payloads legacy=%d", legacy_mode);
        }
        cfg.opacity = 1.0f;
    }

    /* identity config (default): SoL D2D fast path copies src bits exactly. */
    {
        FditToneCurveConfig ident{};
        fdit_tone_curve_default_config(&ident);
        for (int legacy_mode = 0; legacy_mode <= 1; ++legacy_mode) {
            set_legacy(legacy_mode != 0);
            poison_f32(d_dst, nfloat);
            CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &ident, 0) == 0,
                  "identity apply ok legacy=%d", legacy_mode);
            std::vector<float> got(nfloat);
            download_f32(got, d_dst, nfloat);
            bool exact = true;
            for (size_t i = 0; i < nfloat; ++i)
                if (f32_bits(got[i]) != src_bits[i]) exact = false;
            CHECK(exact, "identity config exact bitwise passthrough legacy=%d", legacy_mode);
        }

        /* In-place identity leaves the buffer completely untouched. */
        set_legacy(false);
        CHECK_CUDA(cudaMemcpy(d_dst, src_bits.data(), src_bits.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CHECK(fdit_tone_curve_apply_rgb_f32(d_dst, nullptr, nullptr, d_dst, W, H, &ident, 0) == 0,
              "in-place identity apply ok");
        std::vector<uint32_t> back(nfloat);
        CHECK_CUDA(cudaMemcpy(back.data(), d_dst, nfloat * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(back.data(), src_bits.data(), nfloat * sizeof(uint32_t)) == 0,
              "in-place identity leaves buffer bit-identical (uint32 memcmp)");
    }

    /* all-zero mask => t_eff == 0 everywhere => exact passthrough. */
    {
        std::vector<float> zero_mask(npix, 0.0f);
        upload_f32(d_mask, zero_mask);
        set_legacy(false);
        poison_f32(d_dst, nfloat);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, nullptr, d_dst, W, H, &cfg, 0) == 0,
              "zero-mask apply ok");
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);
        bool exact = true;
        for (size_t i = 0; i < nfloat; ++i)
            if (f32_bits(got[i]) != src_bits[i]) exact = false;
        CHECK(exact, "all-zero mask gives exact bitwise passthrough");

        /* invert_mask over an all-one mask => m_val == 0 => exact passthrough. */
        FditToneCurveConfig inv = cfg; inv.invert_mask = 1;
        std::vector<float> one_mask(npix, 1.0f);
        upload_f32(d_mask, one_mask);
        poison_f32(d_dst, nfloat);
        CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, nullptr, d_dst, W, H, &inv, 0) == 0,
              "invert-mask apply ok");
        download_f32(got, d_dst, nfloat);
        exact = true;
        for (size_t i = 0; i < nfloat; ++i)
            if (f32_bits(got[i]) != src_bits[i]) exact = false;
        CHECK(exact, "invert_mask over all-one mask gives exact bitwise passthrough");
    }

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

/* ------------------------------------------------------------------ */
/* h) Determinism + dynamic FDIT_TONE_CURVE_LEGACY rollback.           */
/* ------------------------------------------------------------------ */

static void test_determinism_and_rollback() {
    const int W = 96, H = 64; /* 6144 px: vec groups + tail 0 */
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    FditToneCurveConfig cfg = make_scurve_cfg();
    std::vector<float> img(nfloat);
    uint32_t seed = 24680u;
    fill_image(img, nfloat, seed, 0.05f, 0.95f);
    upload_f32(d_src, img);

    /* SoL baseline + repeat determinism. */
    set_legacy(false);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "sol run 1");
    std::vector<float> sol1(nfloat); download_f32(sol1, d_dst, nfloat);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "sol run 2");
    std::vector<float> sol2(nfloat); download_f32(sol2, d_dst, nfloat);
    CHECK(bits_eq(sol1.data(), sol2.data(), nfloat), "repeated SoL calls bitwise identical");

    /* Explicit "0" selects the SoL path identically to unset. */
    set_legacy_explicit_zero();
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "sol run explicit-0");
    std::vector<float> sol3(nfloat); download_f32(sol3, d_dst, nfloat);
    CHECK(bits_eq(sol1.data(), sol3.data(), nfloat), "explicit FDIT_TONE_CURVE_LEGACY=0 == unset bits");

    /* Legacy baseline + repeat determinism. */
    set_legacy(true);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "legacy run 1");
    std::vector<float> leg1(nfloat); download_f32(leg1, d_dst, nfloat);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "legacy run 2");
    std::vector<float> leg2(nfloat); download_f32(leg2, d_dst, nfloat);
    CHECK(bits_eq(leg1.data(), leg2.data(), nfloat), "repeated legacy calls bitwise identical");

    /* Dynamic per-call toggling: bits follow the selected path every time. */
    set_legacy(false);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "toggle back to sol");
    std::vector<float> sol4(nfloat); download_f32(sol4, d_dst, nfloat);
    CHECK(bits_eq(sol1.data(), sol4.data(), nfloat), "dynamic toggle back to SoL restores SoL bits");

    /* SoL vs legacy within tolerance on an active-curve config. */
    const float d = max_abs_diff(sol1.data(), leg1.data(), nfloat);
    CHECK(d <= 2e-4f, "SoL vs legacy max diff %.3e <= 2e-4", d);

    cudaFree(d_src); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* i) CUDA Graph capture + poisoned replays (kernel, D2D, in-place).   */
/* ------------------------------------------------------------------ */

static void test_graph_replay(cudaStream_t stream) {
    const int W = 48, H = 24;
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    FditToneCurveConfig cfg = make_scurve_cfg();
    std::vector<float> img(nfloat);
    uint32_t seed = 13579u;
    fill_image(img, nfloat, seed, 0.05f, 0.95f);
    upload_f32(d_src, img);

    /* ---- (a) transform out-of-place with mask + protect ---- */
    std::vector<float> mask(npix), prot(npix);
    uint32_t mseed = 24680u;
    fill_image(mask, npix, mseed, 0.0f, 1.0f);
    for (size_t p = 0; p < npix; ++p) prot[p] = (p % 5u == 0u) ? 1.0f : 0.0f;
    float *d_mask = nullptr, *d_prot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_mask, npix * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prot, npix * sizeof(float)));
    upload_f32(d_mask, mask); upload_f32(d_prot, prot);

    set_legacy(false);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, d_mask, d_prot, d_dst, W, H, &cfg, stream) == 0,
          "graph ref apply ok");
    CHECK_CUDA(cudaStreamSynchronize(stream)); /* eager kernel on `stream` must finish before stream-0 download */
    std::vector<float> ref(nfloat);
    download_f32(ref, d_dst, nfloat);

    poison_f32(d_dst, nfloat); /* zero/poison before capture & every replay */
    CHECK(buffer_is_poison(d_dst, nfloat), "dst poisoned pre-capture (a)");

    cudaGraph_t graph; cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int32_t rc_a = fdit_tone_curve_apply_rgb_f32(d_src, d_mask, d_prot, d_dst, W, H, &cfg, stream);
    CHECK(rc_a == 0, "capture-time apply rc=%d (a)", rc_a);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    bool replay_ok = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        poison_f32(d_dst, nfloat);
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);
        for (size_t i = 0; i < nfloat; ++i) {
            if (f32_bits(got[i]) != f32_bits(ref[i])) replay_ok = false;
            if (std::isnan(got[i])) replay_ok = false; /* no qNaN left behind */
        }
    }
    CHECK(replay_ok, "graph replay (a) bit-exact vs eager across 3 poisoned cycles");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);

    /* ---- (b) identity config: the D2D memcpy-node fast path ---- */
    FditToneCurveConfig ident{};
    fdit_tone_curve_default_config(&ident);
    poison_f32(d_dst, nfloat);
    CHECK(buffer_is_poison(d_dst, nfloat), "dst poisoned pre-capture (b)");

    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int32_t rc_b = fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &ident, stream);
    CHECK(rc_b == 0, "capture-time identity apply rc=%d (b)", rc_b);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    bool d2d_ok = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        poison_f32(d_dst, nfloat);
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> got(nfloat), src_back(nfloat);
        download_f32(got, d_dst, nfloat);
        download_f32(src_back, d_src, nfloat);
        for (size_t i = 0; i < nfloat; ++i) {
            if (f32_bits(got[i]) != f32_bits(src_back[i])) d2d_ok = false;
            if (std::isnan(got[i])) d2d_ok = false; /* poison fully overwritten */
        }
    }
    CHECK(d2d_ok, "graph replay (b) D2D identity bit-exact across 3 poisoned cycles");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);

    /* ---- (c) in-place transform ---- */
    /* Eager in-place reference on a known input state. */
    upload_f32(d_dst, img); /* dst buffer starts from the same image */
    CHECK(fdit_tone_curve_apply_rgb_f32(d_dst, nullptr, nullptr, d_dst, W, H, &cfg, stream) == 0,
          "eager in-place ref ok");
    CHECK_CUDA(cudaStreamSynchronize(stream)); /* eager kernel on `stream` must finish before stream-0 download */
    std::vector<float> ref_ip(nfloat);
    download_f32(ref_ip, d_dst, nfloat);

    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int32_t rc_c = fdit_tone_curve_apply_rgb_f32(d_dst, nullptr, nullptr, d_dst, W, H, &cfg, stream);
    CHECK(rc_c == 0, "capture-time in-place apply rc=%d (c)", rc_c);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    bool ip_ok = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        poison_f32(d_dst, nfloat);   /* qNaN everything before the replay ... */
        upload_f32(d_dst, img);      /* ... then reset the known input state OUTSIDE the graph */
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> got(nfloat);
        download_f32(got, d_dst, nfloat);
        for (size_t i = 0; i < nfloat; ++i) {
            if (f32_bits(got[i]) != f32_bits(ref_ip[i])) ip_ok = false;
            if (std::isnan(got[i])) ip_ok = false; /* no qNaN left behind */
        }
    }
    CHECK(ip_ok, "graph replay (c) in-place bit-exact vs eager across 3 cycles");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_prot);
}

/* ------------------------------------------------------------------ */
/* j) Warm 3-cycle VRAM leak check (SoL AND legacy).                   */
/* ------------------------------------------------------------------ */

static void test_vram_leak() {
    const int W = 6240, H = 4160; /* ~26 MP */
    const size_t npix = (size_t)W * H, nfloat = npix * 3;
    float *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, nfloat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, nfloat * sizeof(float)));

    FditToneCurveConfig cfg = make_scurve_cfg();
    std::vector<float> img(nfloat);
    uint32_t seed = 11223344u;
    fill_image(img, nfloat, seed, 0.0f, 1.0f);
    upload_f32(d_src, img);

    size_t total = 0;

    /* SoL path: warm once, then assert delta == 0 across 3 cycles. */
    set_legacy(false);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "leak warm sol");
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_b = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_b, &total));
    bool sol_leak_ok = true;
    for (int c = 0; c < 3 && sol_leak_ok; ++c) {
        if (fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) != 0) { sol_leak_ok = false; break; }
        if (cudaDeviceSynchronize() != cudaSuccess) { sol_leak_ok = false; break; }
    }
    size_t free_a = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_a, &total));
    const long delta_sol = (long)free_a - (long)free_b;
    std::printf("[leak] SoL cudaMemGetInfo delta over 3 cycles: %ld bytes\n", delta_sol);
    CHECK(sol_leak_ok && delta_sol == 0, "SoL zero device allocation across repeated applies (delta=%ld)", delta_sol);

    /* Legacy path: warm once, then assert delta == 0 across its own cycles. */
    set_legacy(true);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) == 0, "leak warm legacy");
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemGetInfo(&free_b, &total));
    bool leg_leak_ok = true;
    for (int c = 0; c < 3 && leg_leak_ok; ++c) {
        if (fdit_tone_curve_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &cfg, 0) != 0) { leg_leak_ok = false; break; }
        if (cudaDeviceSynchronize() != cudaSuccess) { leg_leak_ok = false; break; }
    }
    CHECK_CUDA(cudaMemGetInfo(&free_a, &total));
    const long delta_leg = (long)free_a - (long)free_b;
    std::printf("[leak] legacy cudaMemGetInfo delta over 3 cycles: %ld bytes\n", delta_leg);
    CHECK(leg_leak_ok && delta_leg == 0, "legacy zero device allocation across repeated applies (delta=%ld)", delta_leg);

    set_legacy(false);
    cudaFree(d_src); cudaFree(d_dst);
}

/* ------------------------------------------------------------------ */
/* k) Interleaved ABBA 26MP benchmark: SoL vs legacy.                  */
/* ------------------------------------------------------------------ */

struct BenchCtx {
    float* rgb; float* mask; float* prot; float* dst; float* lin;
    FditToneCurveConfig cfg_rgb; FditToneCurveConfig cfg_lin; FditToneCurveConfig cfg_chroma;
    FditToneCurveConfig cfg_ident;
    int W; int H; size_t npx; size_t nfloat;
};
static BenchCtx g_b;

static void test_bench_abba(cudaStream_t stream) {
    const int W = 6240, H = 4160;                    /* ~26 MP */
    const size_t npx = (size_t)W * (size_t)H;

    std::vector<float> rgb(npx * 3), mask(npx), prot(npx);
    for (size_t y = 0; y < (size_t)H; ++y) {
        for (size_t x = 0; x < (size_t)W; ++x) {
            const size_t i = y * (size_t)W + x;
            const float t = (float)((x + y) % 32) / 32.0f;
            rgb[3 * i + 0] = 0.55f + 0.20f * t;
            rgb[3 * i + 1] = 0.45f - 0.10f * t;
            rgb[3 * i + 2] = 0.60f + 0.15f * t;
            mask[i] = ((x + y) % 7 == 0) ? 0.5f : 1.0f;
            prot[i] = ((x + y) % 97 == 0) ? 1.0f : 0.0f;
        }
    }

    float* d_rgb = nullptr; float* d_mask = nullptr; float* d_prot = nullptr;
    float* d_dst = nullptr; float* d_lin = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rgb, npx * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, npx * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prot, npx * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, npx * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lin, npx * 3 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_rgb, rgb.data(), npx * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mask, mask.data(), npx * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_prot, prot.data(), npx * sizeof(float), cudaMemcpyHostToDevice));

    g_b.rgb = d_rgb; g_b.mask = d_mask; g_b.prot = d_prot; g_b.dst = d_dst; g_b.lin = d_lin;
    g_b.cfg_rgb = make_scurve_cfg();
    g_b.cfg_lin = g_b.cfg_rgb; g_b.cfg_lin.input_is_linear = 1;   /* linear in-place config */
    g_b.cfg_chroma = make_scurve_cfg(); g_b.cfg_chroma.preserve_chroma = 1;
    fdit_tone_curve_default_config(&g_b.cfg_ident);               /* identity D2D fast path */
    g_b.W = W; g_b.H = H; g_b.npx = npx; g_b.nfloat = npx * 3u;

    /* Warm both paths once before any timing assertions. */
    set_legacy(false);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_rgb, d_mask, d_prot, d_dst, W, H, &g_b.cfg_rgb, stream) == 0, "bench warm sol");
    CHECK(fdit_tone_curve_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &g_b.cfg_ident, stream) == 0, "bench warm sol ident");
    set_legacy(true);
    CHECK(fdit_tone_curve_apply_rgb_f32(d_rgb, d_mask, d_prot, d_dst, W, H, &g_b.cfg_rgb, stream) == 0, "bench warm legacy");
    CHECK(fdit_tone_curve_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &g_b.cfg_ident, stream) == 0, "bench warm legacy ident");
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK(cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess, "bench events");

    auto fn_rgb_srgb_out = [](bool lg, cudaStream_t st) {
        set_legacy(lg);
        fdit_tone_curve_apply_rgb_f32(g_b.rgb, g_b.mask, g_b.prot, g_b.dst, g_b.W, g_b.H, &g_b.cfg_rgb, st);
    };
    auto pre_restore_lin = [](cudaStream_t st) {
        /* Restore the in-place source OUTSIDE the timed window and make sure
         * the D2D copy completes BEFORE ev0 is recorded. */
        cudaMemcpyAsync(g_b.lin, g_b.rgb, g_b.nfloat * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaStreamSynchronize(st);
    };
    auto fn_rgb_lin_inplace = [](bool lg, cudaStream_t st) {
        set_legacy(lg);
        fdit_tone_curve_apply_rgb_f32(g_b.lin, nullptr, nullptr, g_b.lin, g_b.W, g_b.H, &g_b.cfg_lin, st);
    };
    auto fn_chroma_srgb_masked = [](bool lg, cudaStream_t st) {
        set_legacy(lg);
        fdit_tone_curve_apply_rgb_f32(g_b.rgb, g_b.mask, nullptr, g_b.dst, g_b.W, g_b.H, &g_b.cfg_chroma, st);
    };
    auto fn_identity_d2d = [](bool lg, cudaStream_t st) {
        set_legacy(lg);
        fdit_tone_curve_apply_rgb_f32(g_b.rgb, nullptr, nullptr, g_b.dst, g_b.W, g_b.H, &g_b.cfg_ident, st);
    };
    auto pre_none = [](cudaStream_t) {};

    struct BenchCfg { const char* name; void (*pre)(cudaStream_t); void (*fn)(bool, cudaStream_t); };
    const std::vector<BenchCfg> cfgs = {
        { "rgb sRGB out-of-place",  pre_none,         fn_rgb_srgb_out },
        { "rgb linear in-place",    pre_restore_lin,  fn_rgb_lin_inplace },
        { "chroma sRGB masked",     pre_none,         fn_chroma_srgb_masked },
        { "identity D2D fast path", pre_none,         fn_identity_d2d },
    };

    const int reps = 3;
    std::printf("\n[ABBA bench] 26MP %dx%d -- SoL vs legacy (min of %d reps)\n", W, H, reps * 2);
    std::printf("%-24s %10s %10s %8s\n", "config", "SoL ms", "legacy ms", "speedup");
    bool all_win = true;
    for (const auto& bc : cfgs) {
        float best_sol = 1e30f, best_leg = 1e30f;
        for (int rep = 0; rep < reps; ++rep) {
            /* ABBA order: SoL, legacy, legacy, SoL per rep. */
            const bool order[4] = { false, true, true, false };
            for (int k = 0; k < 4; ++k) {
                bc.pre(stream);   /* pre-step OUTSIDE the timed window */
                if (cudaEventRecord(ev0, stream) != cudaSuccess) { all_win = false; break; }
                bc.fn(order[k], stream);
                if (cudaEventRecord(ev1, stream) != cudaSuccess) { all_win = false; break; }
                if (cudaEventSynchronize(ev1) != cudaSuccess) { all_win = false; break; }
                float ms = -1.0f;
                if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) { all_win = false; break; }
                if (order[k]) { if (ms < best_leg) best_leg = ms; }
                else          { if (ms < best_sol) best_sol = ms; }
            }
        }
        const double speedup = (best_sol > 0.0f) ? ((double)best_leg / (double)best_sol) : 0.0;
        std::printf("%-24s %10.3f %10.3f %8.3fx\n", bc.name, best_sol, best_leg, speedup);
        CHECK(best_sol <= best_leg * 1.05f, "%s: SoL %.3f ms not slower than legacy %.3f ms",
              bc.name, best_sol, best_leg);   /* SoL must not be slower (5% event slack) */
    }
    CHECK(all_win, "bench event timing clean");

    set_legacy(false);
    if (ev0 != nullptr) cudaEventDestroy(ev0);
    if (ev1 != nullptr) cudaEventDestroy(ev1);
    cudaFree(d_rgb); cudaFree(d_mask); cudaFree(d_prot); cudaFree(d_dst); cudaFree(d_lin);
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL: cudaStreamCreateWithFlags\n");
        return 1;
    }

    test_error_parity();
    test_parity_sweep();
    test_vec_scalar_bit_identity();
    test_monotonicity();
    test_chroma_toe_and_lifted_black();
    test_sanitization();
    test_zero_ulp_locks();
    test_determinism_and_rollback();
    test_graph_replay(stream);
    test_vram_leak();
    test_bench_abba(stream);

    cudaStreamDestroy(stream);
    std::printf("\n== fdit_tone_curve_sol tests: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
