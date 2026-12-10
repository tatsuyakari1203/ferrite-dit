/* FD-W30v standalone test: fdit_auto_balance Speed-of-Light path
 * (SFU exp2/log2 sRGB transfer helpers + integer-p Minkowski multiply chains +
 * ROI-first measurement + FP32-chunked warp-shuffle solve with deterministic
 * per-block partials + coalesced float4 4-pixel vector kernels for BOTH measure
 * and apply + guarded opacity<=0 D2D fast path, all selected dynamically per
 * call via FDIT_AUTO_BALANCE_LEGACY).
 *
 * Coverage:
 *  - Exhaustive parity of BOTH fdit_auto_balance_solve_f32 and
 *    fdit_auto_balance_apply_rgb_f32 vs FDIT_AUTO_BALANCE_LEGACY=1 AND an
 *    independent CPU FP64 reference across shapes {1x1, 3x2, 7x5, 33x19,
 *    127x129, 512x384}, sRGB & linear domains, p_norm in {1, 2, 3.5, 4, 6},
 *    with/without skin/ROI/protect masks, opacity in {0, 0.5, 1}, in-place
 *    dst==src & out-of-place (src restored cleanly between cases), NaN/Inf/3e38
 *    sanitization, and unaligned (+4B offset) src/dst pointers (scalar
 *    fallback path). Apply parity bounds: FP64 ref <= 3e-5 (golden bound),
 *    SoL-vs-legacy <= 5e-5. Solve parity bounds absorb histogram bin flips
 *    from SFU-vs-powf decode jitter (quantiles <= 8 bins, WB gains <= 1e-3,
 *    exposure <= 0.10 stops, toe <= 6e-2); pixel counts and skin_knee/ceil are
 *    EXACT / bitwise across all three paths.
 *  - Env semantics: unset == "0" selects SoL bitwise-identically; "1" selects
 *    the untouched legacy kernel.
 *  - Strict 0-ULP bitwise NaN preservation on protect_hit and opacity==0 --
 *    both in-place and out-of-place -- compared via uint32_t bits.
 *  - Solve determinism: repeated calls bitwise identical (memcmp of the POD).
 *  - CUDA Graph capture + 5 NaN-poisoned replays bit-identical to the eager
 *    run for apply (out-of-place, in-place, opacity==0 D2D fast path) with
 *    FDIT_AUTO_BALANCE_LEGACY unset.
 *  - Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B for BOTH solve
 *    and apply (SoL pool + legacy warmed once before the delta checks).
 *  - Interleaved ABBA 26MP (6240x4160) benchmark SoL vs legacy across 6 configs:
 *    solve sRGB p=4 unmasked, solve sRGB p=4 skin+50%ROI, solve linear p=3.5,
 *    apply sRGB out-of-place, apply linear in-place (buffer restored OUTSIDE the
 *    timed window), and a full solve+apply pair.
 *
 * CUDA test hygiene: every device buffer is cudaMalloc'd + cudaMemcpyHostToDevice'd
 * (never a host vector pointer passed to a kernel), every byte count is multiplied
 * by sizeof(T), output buffers are poisoned before graph capture & every replay,
 * the pools are warmed once before the delta==0 cycles, std::isnan/std::isinf guard
 * every float comparison and NaN bits are compared via uint32_t. Prints
 * "RESULT: N pass / M fail" and exits 0 iff M == 0. */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_auto_balance.h"

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } \
    else { std::printf("FAIL %s @%d\n", (msg), __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e__)); ++g_fail; } } while (0)

static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float from_bits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

/* ------------------------------------------------------------------ */
/* Independent CPU FP64 reference (exact mirror of the device math).   */
/* ------------------------------------------------------------------ */

static double ab_sanitize_d(double v) {
    if (!std::isfinite(v)) return 0.0;
    if (v < 0.0) return 0.0;
    return v > 1.0 ? 1.0 : v;
}

/* Exact sRGB transfer functions (IEC 61966-2-1) in FP64. */
static double ab_srgb_to_lin_d(double x) { return x <= 0.04045 ? x / 12.92 : std::pow((x + 0.055) / 1.055, 2.4); }
static double ab_lin_to_srgb_d(double x) { return x <= 0.0031308 ? x * 12.92 : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055; }

/* Mirror of the device apply pipeline for ONE unlocked pixel (FP64). */
static void ab_ref_apply_pixel(const float* src3, const float* skin_opt, float out[3],
                               const float sc[3], float toe_offset, float skin_knee, float skin_ceil,
                               float opacity, int input_is_linear) {
    const double or_ = ab_sanitize_d(src3[0]), og_ = ab_sanitize_d(src3[1]), ob_ = ab_sanitize_d(src3[2]);

    const double ir_ = input_is_linear ? or_ : ab_srgb_to_lin_d(or_);
    const double ig_ = input_is_linear ? og_ : ab_srgb_to_lin_d(og_);
    const double ib_ = input_is_linear ? ob_ : ab_srgb_to_lin_d(ob_);

    double r = ir_ * static_cast<double>(sc[0]);
    double g = ig_ * static_cast<double>(sc[1]);
    double b = ib_ * static_cast<double>(sc[2]);

    double y_toe = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    double t = (y_toe - 0.35) * (-1.0 / 0.35); /* smoothstep(0.35 -> 0.0) parameterization */
    t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    const double ss = t * t * (3.0 - 2.0 * t);
    const double add = toe_offset * ss * ss;
    r += add; g += add; b += add;
    if (r < 0.0) r = 0.0;
    if (g < 0.0) g = 0.0;
    if (b < 0.0) b = 0.0;

    const double sm = (skin_opt != nullptr) ? ab_sanitize_d(*skin_opt) : 0.0;
    if (sm > 0.0) {
        const double y2 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (y2 > skin_knee) {
            const double d = y2 - skin_knee;
            const double f = d / (1.0 + d / (skin_ceil - skin_knee)); /* asymptotes to skin_ceil */
            const double yn = skin_knee + f;
            double rho = yn / y2; /* uniform scale keeps chromaticity ratios exact */
            rho = 1.0 + sm * (rho - 1.0);
            r *= rho; g *= rho; b *= rho;
        }
    }

    r = ir_ + opacity * (r - ir_);
    g = ig_ + opacity * (g - ig_);
    b = ib_ + opacity * (b - ib_);
    if (!input_is_linear) { r = ab_lin_to_srgb_d(r); g = ab_lin_to_srgb_d(g); b = ab_lin_to_srgb_d(b); }
    out[0] = static_cast<float>(r < 0.0 ? 0.0 : (r > 1.0 ? 1.0 : r));
    out[1] = static_cast<float>(g < 0.0 ? 0.0 : (g > 1.0 ? 1.0 : g));
    out[2] = static_cast<float>(b < 0.0 ? 0.0 : (b > 1.0 ? 1.0 : b));
}

/* ------------------------------------------------------------------ */
/* Independent CPU FP64 solve reference: FP64 measurement mirror + the */
/* identical analytic host solve (quantiles / WB / EV / toe / skin).   */
/* ------------------------------------------------------------------ */

struct AbRefStats {
    double acc[3];
    unsigned hist_g[1024];
    unsigned hist_s[1024];
    unsigned long long valid, skin;
};

static void ab_ref_measure(const std::vector<float>& rgb, const std::vector<float>* skin_opt,
                           const std::vector<float>* roi_opt, size_t npx, double p_norm, int is_linear,
                           AbRefStats& st) {
    st.acc[0] = st.acc[1] = st.acc[2] = 0.0;
    std::memset(st.hist_g, 0, sizeof(st.hist_g));
    std::memset(st.hist_s, 0, sizeof(st.hist_s));
    st.valid = 0ull; st.skin = 0ull;
    for (size_t i = 0; i < npx; ++i) {
        if (roi_opt != nullptr && ab_sanitize_d((*roi_opt)[i]) <= 0.5) continue; /* ROI-first exclusion */
        const double r = is_linear ? ab_sanitize_d(rgb[(size_t)3 * i])       : ab_srgb_to_lin_d(ab_sanitize_d(rgb[(size_t)3 * i]));
        const double g = is_linear ? ab_sanitize_d(rgb[(size_t)3 * i + 1])   : ab_srgb_to_lin_d(ab_sanitize_d(rgb[(size_t)3 * i + 1]));
        const double b = is_linear ? ab_sanitize_d(rgb[(size_t)3 * i + 2])   : ab_srgb_to_lin_d(ab_sanitize_d(rgb[(size_t)3 * i + 2]));
        ++st.valid;
        const double y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        unsigned bin = static_cast<unsigned>(y * 1024.0);
        if (bin > 1023u) bin = 1023u;
        st.hist_g[bin]++;
        if (skin_opt != nullptr && ab_sanitize_d((*skin_opt)[i]) > 0.5) { st.hist_s[bin]++; st.skin++; }
        st.acc[0] += std::pow(r, p_norm);
        st.acc[1] += std::pow(g, p_norm);
        st.acc[2] += std::pow(b, p_norm);
    }
}

/* Histogram quantile with within-bin linear interpolation over [0,1) — mirrors fdit_ab_quantile. */
static double ab_ref_quantile(const unsigned* hist, unsigned long long total, double q) {
    if (total == 0ull) return 0.0;
    const double pos = q * static_cast<double>(total);
    unsigned long long cum = 0ull;
    for (int b = 0; b < 1024; ++b) {
        const unsigned long long c = hist[b];
        if (c > 0ull && static_cast<double>(cum) + static_cast<double>(c) >= pos) {
            double frac = (pos - static_cast<double>(cum)) / static_cast<double>(c);
            if (frac < 0.0) frac = 0.0;
            if (frac > 1.0) frac = 1.0;
            return (static_cast<double>(b) + frac) / 1024.0;
        }
        cum += c;
    }
    return 1.0;
}

static FditAutoBalanceSolution ab_ref_solve(const AbRefStats& st, const FditAutoBalanceTargets& targets) {
    FditAutoBalanceSolution sol{};
    const unsigned long long valid_pixels = st.valid, skin_pixels = st.skin;
    if (valid_pixels == 0ull) return sol;

    const double p = static_cast<double>(targets.wb_p_norm);
    const double n_inv = 1.0 / static_cast<double>(valid_pixels);
    double m[3];
    for (int c = 0; c < 3; ++c) m[c] = std::pow(st.acc[c] * n_inv, 1.0 / p);
    const double gm = std::cbrt(m[0] * m[1] * m[2]);
    const double lo = 1.0 / static_cast<double>(targets.max_wb_gain);
    const double hi = static_cast<double>(targets.max_wb_gain);
    const double s_wb = static_cast<double>(targets.wb_strength);
    if (!(gm > 1e-8)) {
        sol.wb_gain[0] = sol.wb_gain[1] = sol.wb_gain[2] = 1.0f;
    } else {
        double base[3];
        for (int c = 0; c < 3; ++c) {
            base[c] = gm / m[c];
            if (base[c] < lo) base[c] = lo;
            if (base[c] > hi) base[c] = hi;
        }
        const double gmn = std::cbrt(base[0] * base[1] * base[2]);
        if (gmn > 1e-12) { for (int c = 0; c < 3; ++c) base[c] /= gmn; }
        for (int c = 0; c < 3; ++c) sol.wb_gain[c] = static_cast<float>(std::pow(base[c], s_wb));
    }

    const double p05_meas = ab_ref_quantile(st.hist_g, valid_pixels, 0.005);
    const double p50_meas = ab_ref_quantile(st.hist_g, valid_pixels, 0.5);
    const double p95_skin_meas = (skin_pixels > 0ull) ? ab_ref_quantile(st.hist_s, skin_pixels, 0.95)
                                                      : ab_ref_quantile(st.hist_g, valid_pixels, 0.95);

    double ev = std::log2(static_cast<double>(targets.target_p50_luma) / std::max(p50_meas, 1e-6));
    const double ev_cap = static_cast<double>(targets.max_ev_shift);
    if (ev > ev_cap) ev = ev_cap;
    if (ev < -ev_cap) ev = -ev_cap;
    sol.exposure_scale = static_cast<float>(std::exp2(ev));

    double tt = (p05_meas - 0.35) * (-1.0 / 0.35);
    if (tt < 0.0) tt = 0.0; else if (tt > 1.0) tt = 1.0;
    const double ssq = tt * tt * (3.0 - 2.0 * tt);
    double comp = ssq * ssq;
    if (comp < 0.25) comp = 0.25;
    if (comp > 1.0) comp = 1.0;
    double toe = (static_cast<double>(targets.target_p05_luma) - p05_meas * static_cast<double>(sol.exposure_scale)) / comp;
    if (toe > 0.35) toe = 0.35;
    if (toe < -0.35) toe = -0.35;
    sol.toe_offset = static_cast<float>(toe);

    double knee = static_cast<double>(targets.target_p95_skin) * 0.85;
    if (knee < 0.25) knee = 0.25;
    if (knee > 0.88) knee = 0.88;
    double ceil_ = static_cast<double>(targets.target_p95_skin);
    if (ceil_ < knee + 0.01) ceil_ = knee + 0.01;
    if (ceil_ > 0.98) ceil_ = 0.98;
    sol.skin_knee = static_cast<float>(knee);
    sol.skin_ceil = static_cast<float>(ceil_);

    sol.measured_p05 = static_cast<float>(p05_meas);
    sol.measured_p50 = static_cast<float>(p50_meas);
    sol.measured_p95_skin = static_cast<float>(p95_skin_meas);
    sol.valid_pixels = static_cast<int32_t>(valid_pixels > 2147483647ull ? 2147483647ull : valid_pixels);
    sol.skin_pixels = static_cast<int32_t>(skin_pixels > 2147483647ull ? 2147483647ull : skin_pixels);
    return sol;
}

/* ------------------------------------------------------------------ */
/* Parity tolerances (documented consequences of SFU-vs-powf jitter and */
/* histogram quantization; counts/knee/ceil are exact or bitwise).     */
/* ------------------------------------------------------------------ */

static const float APPLY_REF_TOL   = 3e-5f; /* golden-suite bound vs FP64 ref */
static const float APPLY_SOL_LEG_TOL = 5e-5f; /* SoL vs legacy FP32 pipelines */
static const double SOLVE_Q_TOL    = 8e-3;  /* ~8 histogram bins (bin width 9.77e-4) */
static const double SOLVE_WB_TOL   = 1e-3;
static const double SOLVE_EV_TOL   = 0.10;  /* stops (log2 ratio) */
static const double SOLVE_TOE_TOL  = 6e-2;

static void fill_lcg(float* buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)(s >> 8)) * (1.0f / 16777216.0f); /* [0,1) */
    }
}

/* Compare two solved solutions across all three paths with the documented bounds. */
static void cmp_sol(const FditAutoBalanceSolution& x, const FditAutoBalanceSolution& y, const char* tag) {
    CHECK(x.valid_pixels == y.valid_pixels, "solve parity: valid_pixels exact");
    CHECK(x.skin_pixels == y.skin_pixels, "solve parity: skin_pixels exact");
    CHECK(std::fabs(static_cast<double>(x.measured_p05) - y.measured_p05) <= SOLVE_Q_TOL, "solve parity: measured_p05");
    CHECK(std::fabs(static_cast<double>(x.measured_p50) - y.measured_p50) <= SOLVE_Q_TOL, "solve parity: measured_p50");
    CHECK(std::fabs(static_cast<double>(x.measured_p95_skin) - y.measured_p95_skin) <= SOLVE_Q_TOL, "solve parity: measured_p95_skin");
    for (int c = 0; c < 3; ++c) {
        CHECK(std::fabs(static_cast<double>(x.wb_gain[c]) - y.wb_gain[c]) <= SOLVE_WB_TOL, "solve parity: wb_gain");
        CHECK(std::isfinite(x.wb_gain[c]), "solve parity: wb_gain finite");
    }
    CHECK(std::isfinite(x.exposure_scale) && x.exposure_scale > 0.0f && std::isfinite(y.exposure_scale) && y.exposure_scale > 0.0f,
          "solve parity: exposure finite positive");
    const double ev_ratio = std::log2(static_cast<double>(x.exposure_scale) / static_cast<double>(y.exposure_scale));
    CHECK(std::fabs(ev_ratio) <= SOLVE_EV_TOL, "solve parity: exposure within 0.10 stops");
    CHECK(std::fabs(static_cast<double>(x.toe_offset) - y.toe_offset) <= SOLVE_TOE_TOL, "solve parity: toe_offset");
    CHECK(bits(x.skin_knee) == bits(y.skin_knee), "solve parity: skin_knee bitwise");
    CHECK(bits(x.skin_ceil) == bits(y.skin_ceil), "solve parity: skin_ceil bitwise");
    CHECK(std::isfinite(x.toe_offset) && std::isfinite(x.skin_knee) && std::isfinite(x.skin_ceil), "solve parity: toe/skin finite");
    (void)tag;
}

/* ------------------------------------------------------------------ */
/* Exhaustive parity driver: SoL vs legacy vs FP64 ref, ip vs oop.     */
/* ------------------------------------------------------------------ */

struct AbCase { char name[48]; float p_norm; int lin; bool use_skin; bool use_roi; bool use_prot; float opacity; };

static void build_cases(std::vector<AbCase>& cases, bool full) {
    const float ps_full[] = {1.0f, 2.0f, 3.5f, 4.0f, 6.0f};
    const float ps_red[]  = {4.0f, 3.5f};
    const float* ps = full ? ps_full : ps_red;
    const int np = full ? 5 : 2;
    for (int ipn = 0; ipn < np; ++ipn) {
        for (int lin = 0; lin <= 1; ++lin) {
            const int ncombo = full ? 4 : 2; /* full: none / skin / skin+roi / skin+roi+prot */
            for (int combo = 0; combo < ncombo; ++combo) {
                for (int oi = 0; oi < 3; ++oi) {
                    AbCase c{};
                    c.p_norm = ps[ipn];
                    c.lin = lin;
                    c.opacity = oi == 0 ? 1.0f : (oi == 1 ? 0.5f : 0.0f);
                    c.use_skin = full ? (combo >= 1) : true;
                    c.use_roi  = full ? (combo >= 2) : true;
                    c.use_prot = full ? (combo == 3) : true;
                    std::snprintf(c.name, sizeof(c.name), "p%.1f_lin%d_c%d_op%.1f", c.p_norm, c.lin, combo, c.opacity);
                    cases.push_back(c);
                }
            }
        }
    }
}

static void run_parity(int W, int H, uint32_t seed, bool un_src, bool un_dst) {
    const size_t plane_n = (size_t)W * H;
    const size_t img_n   = plane_n * 3u;
    const size_t img_bytes   = img_n * sizeof(float);
    const size_t plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n), h_roi(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, seed);
    fill_lcg(h_skin.data(), plane_n, seed ^ 0x9E3779B9u);
    fill_lcg(h_roi.data(), plane_n, seed ^ 0xDEADBEEFu);
    fill_lcg(h_prot.data(), plane_n, seed ^ 0x51ED270Bu);

    /* Deterministic mask structure: skin every 3rd pixel, ROI half the frame. */
    for (size_t i = 0; i < plane_n; ++i) {
        h_skin[i] = ((i % 3u) == 0u) ? 1.0f : 0.0f;
        h_roi[i]  = ((i / 7u) % 2u == 0u) ? 1.0f : 0.0f;
        h_prot[i] = (i % 17u == 3u) ? 1.0f : h_prot[i] * 0.5f; /* keep most protect values below thresh */
    }

    /* Sanitization specials: NaN / +-Inf / 3e38 / negative / >1 samples. */
    if (img_n >= 18) { h_src[0] = NAN; h_src[1] = INFINITY; h_src[2] = -INFINITY; h_src[3] = 3e38f; h_src[4] = -0.5f; h_src[5] = 1.7f; }
    if (plane_n >= 8) { h_skin[7] = NAN; h_roi[6] = NAN; } /* non-finite masks sanitize to excluded/zero on BOTH paths */

    /* Guaranteed protect hits carrying NaN payloads + signed zeros (ULP-checked inside parity). */
    if (plane_n >= 6 && img_n >= 18) {
        h_prot[5] = 1.0f;
        h_src[5 * 3 + 0] = NAN;
        h_src[5 * 3 + 1] = INFINITY;
        h_src[5 * 3 + 2] = -NAN; /* NaN payload preserved bitwise through the locked passthrough */
    }

    float *src = nullptr, *dst_a = nullptr, *dst_b = nullptr, *dst_c = nullptr;
    float *skin = nullptr, *roi = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes + 4)); CU(cudaMalloc(&dst_a, img_bytes + 4));
    CU(cudaMalloc(&dst_b, img_bytes + 4)); CU(cudaMalloc(&dst_c, img_bytes + 4));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&roi, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));

    float* srcp  = src  + (un_src ? 1 : 0);
    float* dstap = dst_a + (un_dst ? 1 : 0);

    /* Upload through the ACTUAL (possibly +4B-offset) pointers the kernels see. */
    CU(cudaMemcpy(srcp, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(roi, h_roi.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    const bool full = (plane_n <= (size_t)127 * 129);
    std::vector<AbCase> cases;
    build_cases(cases, full);

    double worst_ref = 0.0, worst_ab = 0.0;
    int viol_ref = 0, viol_ab = 0, viol_ip = 0, viol_ulp = 0, viol_solve = 0;

    for (const AbCase& cc : cases) {
        FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
        t.wb_p_norm = cc.p_norm; t.input_is_linear = cc.lin; t.opacity = cc.opacity;

        float* mp = cc.use_skin ? skin : nullptr;
        float* rp = cc.use_roi ? roi : nullptr;
        float* pp = cc.use_prot ? prot : nullptr;

        /* ---- solve parity: SoL vs legacy vs independent CPU FP64 reference ---- */
        FditAutoBalanceSolution sol_s{}, sol_l{}, sol_r{};
        unsetenv("FDIT_AUTO_BALANCE_LEGACY");
        CHECK(fdit_auto_balance_solve_f32(srcp, mp, rp, W, H, &t, &sol_s, nullptr) == 0, "parity solve SoL rc==0");
        setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1);
        CHECK(fdit_auto_balance_solve_f32(srcp, mp, rp, W, H, &t, &sol_l, nullptr) == 0, "parity solve legacy rc==0");
        unsetenv("FDIT_AUTO_BALANCE_LEGACY");

        AbRefStats st{};
        ab_ref_measure(h_src, cc.use_skin ? &h_skin : nullptr, cc.use_roi ? &h_roi : nullptr, plane_n,
                       static_cast<double>(cc.p_norm), cc.lin, st);
        sol_r = ab_ref_solve(st, t);

        cmp_sol(sol_s, sol_l, "sol_vs_legacy");
        cmp_sol(sol_s, sol_r, "sol_vs_ref");
        if (!(sol_s.valid_pixels == sol_l.valid_pixels && sol_s.skin_pixels == sol_l.skin_pixels)) ++viol_solve;

        /* ---- apply parity: SoL oop vs legacy oop vs FP64 ref vs SoL in-place ---- */
        CU(cudaMemset(dstap, 0xFF, img_bytes)); /* poison every destination with NaN bit patterns */
        CU(cudaMemset(dst_b, 0xFF, img_bytes));
        CU(cudaMemset(dst_c, 0xFF, img_bytes));

        unsetenv("FDIT_AUTO_BALANCE_LEGACY");
        CHECK(fdit_auto_balance_apply_rgb_f32(srcp, mp, pp, dstap, W, H, &sol_s, &t, nullptr) == 0, "parity apply SoL rc==0");
        CU(cudaDeviceSynchronize());

        setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1);
        CHECK(fdit_auto_balance_apply_rgb_f32(srcp, mp, pp, dst_b, W, H, &sol_l, &t, nullptr) == 0, "parity apply legacy rc==0");
        CU(cudaDeviceSynchronize());
        unsetenv("FDIT_AUTO_BALANCE_LEGACY");

        /* SoL in-place: restore the dedicated buffer from the pristine src copy first
         * (src itself is NEVER written by any apply — it stays clean between cases). */
        float* ip_buf = dst_c + (un_dst ? 1 : 0);
        CU(cudaMemset(ip_buf, 0xFF, img_bytes));
        CU(cudaMemcpyAsync(ip_buf, srcp, img_bytes, cudaMemcpyDeviceToDevice, 0));
        CU(cudaStreamSynchronize(0));
        CHECK(fdit_auto_balance_apply_rgb_f32(ip_buf, mp, pp, ip_buf, W, H, &sol_s, &t, nullptr) == 0, "parity apply in-place rc==0");
        CU(cudaDeviceSynchronize());

        std::vector<float> h_a(img_n), h_b(img_n), h_c(img_n);
        CU(cudaMemcpy(h_a.data(), dstap, img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_b.data(), dst_b, img_bytes, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(h_c.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));

        const float sc[3] = { sol_s.wb_gain[0] * sol_s.exposure_scale,
                              sol_s.wb_gain[1] * sol_s.exposure_scale,
                              sol_s.wb_gain[2] * sol_s.exposure_scale };

        for (size_t p = 0; p < plane_n; ++p) {
            const float* spx = h_src.data() + p * 3;
            const bool locked = (cc.opacity <= 0.0f) ||
                                (cc.use_prot && std::isfinite(h_prot[p]) && (h_prot[p] >= t.protect_thresh));
            if (locked) {
                /* Strict 0-ULP bitwise preservation: oop bit-copy AND in-place untouched. */
                for (int c = 0; c < 3; ++c) {
                    if (bits(h_a[p * 3 + c]) != bits(spx[c])) ++viol_ulp;
                    if (bits(h_c[p * 3 + c]) != bits(spx[c])) ++viol_ulp;
                }
                continue;
            }
            float ref[3];
            ab_ref_apply_pixel(spx, cc.use_skin ? &h_skin[p] : nullptr, ref, sc, sol_s.toe_offset,
                               sol_s.skin_knee, sol_s.skin_ceil, cc.opacity, cc.lin);
            for (int c = 0; c < 3; ++c) {
                const float da = std::fabs(ref[c] - h_a[p * 3 + c]);
                const float dab = std::fabs(h_a[p * 3 + c] - h_b[p * 3 + c]);
                if (std::isnan(da) || std::isnan(dab)) { ++viol_ref; ++viol_ab; continue; }
                worst_ref = std::max(worst_ref, static_cast<double>(da)); /* true max err regardless of tolerance */
                worst_ab = std::max(worst_ab, static_cast<double>(dab));
                if (da > APPLY_REF_TOL) ++viol_ref;
                if (dab > APPLY_SOL_LEG_TOL) ++viol_ab;
                if (bits(h_c[p * 3 + c]) != bits(h_a[p * 3 + c])) ++viol_ip; /* in-place == out-of-place bitwise */
            }
        }

        /* Restore the pristine src on device before the next case (belt-and-braces: no apply ever writes src). */
        CU(cudaMemcpyAsync(srcp, h_src.data(), img_bytes, cudaMemcpyHostToDevice, 0));
        CU(cudaStreamSynchronize(0));
    }

    CHECK(viol_solve == 0, "parity: solve field violations == 0");
    CHECK(viol_ref == 0, "parity vs FP64 CPU reference <= 3e-5");
    CHECK(viol_ab == 0, "parity vs legacy kernel <= 5e-5");
    CHECK(viol_ip == 0, "in-place bitwise identical to out-of-place");
    CHECK(viol_ulp == 0, "strict 0-ULP locked-passthrough bitwise preservation");

    std::printf("INFO parity %dx%d%s%s cases=%zu worst_ref=%.3e worst_sol_vs_legacy=%.3e\n",
                W, H, un_src ? " unaligned-src" : "", un_dst ? " unaligned-dst" : "", cases.size(), worst_ref, worst_ab);

    CU(cudaFree(src)); CU(cudaFree(dst_a)); CU(cudaFree(dst_b)); CU(cudaFree(dst_c));
    CU(cudaFree(skin)); CU(cudaFree(roi)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Env semantics: unset == "0" selects SoL bitwise-identically.        */
/* ------------------------------------------------------------------ */

static void test_env_semantics() {
    const int W = 7, H = 5;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n);
    fill_lcg(h_src.data(), img_n, 31u);
    fill_lcg(h_skin.data(), plane_n, 32u);

    float *src = nullptr, *dst1 = nullptr, *dst2 = nullptr, *dst3 = nullptr, *skin = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst1, img_bytes));
    CU(cudaMalloc(&dst2, img_bytes)); CU(cudaMalloc(&dst3, img_bytes)); CU(cudaMalloc(&skin, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    FditAutoBalanceSolution s1{}, s2{}, s3{};

    unsetenv("FDIT_AUTO_BALANCE_LEGACY"); /* SoL path */
    CHECK(fdit_auto_balance_solve_f32(src, skin, nullptr, W, H, &t, &s1, nullptr) == 0, "env: unset solve");
    CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, nullptr, dst1, W, H, &s1, &t, nullptr) == 0, "env: unset apply");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_AUTO_BALANCE_LEGACY", "0", 1); /* must also select SoL */
    CHECK(fdit_auto_balance_solve_f32(src, skin, nullptr, W, H, &t, &s2, nullptr) == 0, "env: '0' solve");
    CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, nullptr, dst2, W, H, &s2, &t, nullptr) == 0, "env: '0' apply");
    CU(cudaDeviceSynchronize());

    setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1); /* legacy kernel */
    CHECK(fdit_auto_balance_solve_f32(src, skin, nullptr, W, H, &t, &s3, nullptr) == 0, "env: '1' solve");
    CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, nullptr, dst3, W, H, &s3, &t, nullptr) == 0, "env: '1' apply");
    CU(cudaDeviceSynchronize());
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");

    CHECK(std::memcmp(&s1, &s2, sizeof(FditAutoBalanceSolution)) == 0, "env: unset=='0' solve bitwise identical");
    std::vector<float> h1(img_n), h2(img_n), h3(img_n);
    CU(cudaMemcpy(h1.data(), dst1, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h2.data(), dst2, img_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(h3.data(), dst3, img_bytes, cudaMemcpyDeviceToHost));
    int mism = 0;
    for (size_t i = 0; i < img_n; ++i) {
        if (bits(h1[i]) != bits(h2[i])) ++mism; /* unset == "0" bitwise */
        if (std::isnan(h3[i]) || std::isinf(h3[i])) ++mism; /* legacy output finite */
    }
    CHECK(mism == 0, "env semantics: unset=='0' apply bitwise identical + legacy finite");
    std::printf("PASS env_semantics\n");

    CU(cudaFree(src)); CU(cudaFree(dst1)); CU(cudaFree(dst2)); CU(cudaFree(dst3)); CU(cudaFree(skin));
}

/* ------------------------------------------------------------------ */
/* Strict 0-ULP bitwise NaN preservation (protect hits / opacity==0).  */
/* ------------------------------------------------------------------ */

static void test_ulp_bitwise() {
    const int W = 8, H = 4; /* 32 pixels */
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 55u);
    fill_lcg(h_prot.data(), plane_n, 56u);

    /* Protect hits carrying NaN payloads / Inf / signed-zero bits. */
    h_prot[3] = 1.0f;
    h_src[3 * 3 + 0] = NAN;
    h_src[3 * 3 + 1] = INFINITY;
    h_src[3 * 3 + 2] = -NAN; /* quiet-NaN payload */
    h_prot[7] = 1.0f;
    h_src[7 * 3 + 0] = from_bits(0x80000000u); /* -0.0 */
    h_src[7 * 3 + 1] = 3e38f;
    h_src[7 * 3 + 2] = -INFINITY;

    float *src = nullptr, *dst_oop = nullptr, *dst_ip = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_oop, img_bytes));
    CU(cudaMalloc(&dst_ip, img_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    FditAutoBalanceSolution sol{};
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");
    CHECK(fdit_auto_balance_solve_f32(src, nullptr, nullptr, W, H, &t, &sol, nullptr) == 0, "ulp solve ok");

    /* Out-of-place: poison then apply; protected pixels bitwise-preserved. */
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_auto_balance_apply_rgb_f32(src, nullptr, prot, dst_oop, W, H, &sol, &t, nullptr) == 0, "ulp oop apply");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_oop(img_n);
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));

    /* In-place: preload a copy of src, apply dst==src; protected pixels untouched. */
    CU(cudaMemset(dst_ip, 0xFF, img_bytes));
    CU(cudaMemcpyAsync(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
    CU(cudaStreamSynchronize(0));
    CHECK(fdit_auto_balance_apply_rgb_f32(dst_ip, nullptr, prot, dst_ip, W, H, &sol, &t, nullptr) == 0, "ulp ip apply");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip(img_n);
    CU(cudaMemcpy(h_ip.data(), dst_ip, img_bytes, cudaMemcpyDeviceToHost));

    int viol = 0;
    for (size_t p = 0; p < plane_n; ++p) {
        const bool locked = std::isfinite(h_prot[p]) && (h_prot[p] >= t.protect_thresh);
        if (!locked) continue;
        for (int c = 0; c < 3; ++c) {
            if (bits(h_oop[p * 3 + c]) != bits(h_src[p * 3 + c])) ++viol;
            if (bits(h_ip[p * 3 + c]) != bits(h_src[p * 3 + c])) ++viol;
        }
    }
    CHECK(viol == 0, "ulp: protect-hit NaN/Inf/-0.0 bits preserved bitwise (oop + ip)");

    /* Unprotected pixels actually processed (differ from the pristine source somewhere). */
    bool any_changed = false;
    for (size_t p = 0; p < plane_n && !any_changed; ++p) {
        const bool locked = std::isfinite(h_prot[p]) && (h_prot[p] >= t.protect_thresh);
        if (locked) continue;
        for (int c = 0; c < 3; ++c) if (bits(h_oop[p * 3 + c]) != bits(h_src[p * 3 + c])) { any_changed = true; break; }
    }
    CHECK(any_changed, "ulp: unprotected pixels processed");

    /* opacity == 0: exact full-image bitwise passthrough, in-place AND out-of-place. */
    FditAutoBalanceTargets t0 = t; t0.opacity = 0.0f;
    CU(cudaMemset(dst_oop, 0xFF, img_bytes));
    CHECK(fdit_auto_balance_apply_rgb_f32(src, nullptr, nullptr, dst_oop, W, H, &sol, &t0, nullptr) == 0, "ulp op0 oop apply");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_oop.data(), dst_oop, img_bytes, cudaMemcpyDeviceToHost));
    int viol_op0 = 0;
    for (size_t i = 0; i < img_n; ++i) if (bits(h_oop[i]) != bits(h_src[i])) ++viol_op0;
    CHECK(viol_op0 == 0, "ulp: opacity==0 oop exact bitwise passthrough");

    CU(cudaMemcpyAsync(dst_ip, src, img_bytes, cudaMemcpyDeviceToDevice, 0));
    CU(cudaStreamSynchronize(0));
    CHECK(fdit_auto_balance_apply_rgb_f32(dst_ip, nullptr, nullptr, dst_ip, W, H, &sol, &t0, nullptr) == 0, "ulp op0 ip apply");
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h_ip.data(), dst_ip, img_bytes, cudaMemcpyDeviceToHost));
    viol_op0 = 0;
    for (size_t i = 0; i < img_n; ++i) if (bits(h_ip[i]) != bits(h_src[i])) ++viol_op0;
    CHECK(viol_op0 == 0, "ulp: opacity==0 in-place exact bitwise passthrough");

    std::printf("PASS ulp_bitwise\n");
    CU(cudaFree(src)); CU(cudaFree(dst_oop)); CU(cudaFree(dst_ip)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Solve determinism: repeated calls bitwise identical.                */
/* ------------------------------------------------------------------ */

static void test_solve_determinism() {
    const int W = 33, H = 19;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n), h_roi(plane_n);
    fill_lcg(h_src.data(), img_n, 77u);
    fill_lcg(h_skin.data(), plane_n, 78u);
    fill_lcg(h_roi.data(), plane_n, 79u);
    for (size_t i = 0; i < plane_n; ++i) { h_skin[i] = ((i % 5u) == 0u) ? 1.0f : 0.0f; h_roi[i] = ((i % 2u) == 0u) ? 1.0f : 0.0f; }

    float *src = nullptr, *skin = nullptr, *roi = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&roi, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(roi, h_roi.data(), plane_bytes, cudaMemcpyHostToDevice));

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    t.wb_p_norm = 3.5f; /* non-integer p -> SFU exp2/log2 branch */
    FditAutoBalanceSolution s1{}, s2{}, s3{};

    unsetenv("FDIT_AUTO_BALANCE_LEGACY");
    CHECK(fdit_auto_balance_solve_f32(src, skin, roi, W, H, &t, &s1, nullptr) == 0, "determinism solve #1");
    CHECK(fdit_auto_balance_solve_f32(src, skin, roi, W, H, &t, &s2, nullptr) == 0, "determinism solve #2");
    CHECK(std::memcmp(&s1, &s2, sizeof(FditAutoBalanceSolution)) == 0, "determinism: SoL repeated solves bitwise identical");

    setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1);
    CHECK(fdit_auto_balance_solve_f32(src, skin, roi, W, H, &t, &s3, nullptr) == 0, "determinism legacy solve");
    FditAutoBalanceSolution s4{};
    CHECK(fdit_auto_balance_solve_f32(src, skin, roi, W, H, &t, &s4, nullptr) == 0, "determinism legacy solve #2");
    CHECK(std::memcmp(&s3, &s4, sizeof(FditAutoBalanceSolution)) == 0, "determinism: legacy repeated solves bitwise identical");
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");

    /* Empty-ROI guard: both paths must report -2 when no pixel is ROI-valid. */
    std::vector<float> h_roi0(plane_n, 0.0f);
    float* roi0 = nullptr;
    CU(cudaMalloc(&roi0, plane_bytes));
    CU(cudaMemcpy(roi0, h_roi0.data(), plane_bytes, cudaMemcpyHostToDevice));
    FditAutoBalanceSolution sx{};
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");
    CHECK(fdit_auto_balance_solve_f32(src, nullptr, roi0, W, H, &t, &sx, nullptr) == -2, "empty ROI SoL -> -2");
    setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1);
    CHECK(fdit_auto_balance_solve_f32(src, nullptr, roi0, W, H, &t, &sx, nullptr) == -2, "empty ROI legacy -> -2");
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");

    std::printf("PASS solve_determinism\n");
    CU(cudaFree(src)); CU(cudaFree(skin)); CU(cudaFree(roi)); CU(cudaFree(roi0));
}

/* ------------------------------------------------------------------ */
/* CUDA Graph capture + 5 NaN-poisoned replays bit-identical to eager. */
/* ------------------------------------------------------------------ */

static void test_graph() {
    const int W = 64, H = 64;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n), h_prot(plane_n);
    fill_lcg(h_src.data(), img_n, 71u);
    fill_lcg(h_skin.data(), plane_n, 72u);
    fill_lcg(h_prot.data(), plane_n, 73u);
    for (size_t i = 0; i < plane_n; ++i) { h_skin[i] = ((i % 4u) == 0u) ? 1.0f : 0.0f; h_prot[i] = (i % 23u == 5u) ? 1.0f : 0.0f; }

    float *src = nullptr, *dst_e = nullptr, *dst_g = nullptr, *ip_buf = nullptr;
    float *skin = nullptr, *prot = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst_e, img_bytes));
    CU(cudaMalloc(&dst_g, img_bytes)); CU(cudaMalloc(&ip_buf, img_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&prot, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(prot, h_prot.data(), plane_bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CU(cudaStreamCreate(&stream));

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    FditAutoBalanceSolution sol{};
    unsetenv("FDIT_AUTO_BALANCE_LEGACY"); /* SoL path under capture */
    CHECK(fdit_auto_balance_solve_f32(src, skin, nullptr, W, H, &t, &sol, nullptr) == 0, "graph solve ok");

    /* ---- (1) Out-of-place active grade: eager reference bits. ---- */
    CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, prot, dst_e, W, H, &sol, &t, nullptr) == 0, "graph eager oop");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ref(img_n);
    CU(cudaMemcpy(h_ref.data(), dst_e, img_bytes, cudaMemcpyDeviceToHost));

    /* Poison BEFORE capture. */
    CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap = fdit_auto_balance_apply_rgb_f32(src, skin, prot, dst_g, W, H, &sol, &t, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap == 0 && graph != nullptr, "graph capture oop rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<float> h_rep(img_n);
    for (int r = 1; r <= 5; ++r) {
        /* Poison with NaN bits BEFORE every replay. */
        CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(h_rep.data(), dst_g, img_bytes, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i) {
            if (std::isnan(h_rep[i])) { ++mism; continue; } /* NaN-poison never survives a replay */
            if (bits(h_rep[i]) != bits(h_ref[i])) ++mism;
        }
        CHECK(mism == 0, "graph oop replay bitwise identical to eager (poisoned)");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    /* ---- (2) In-place dst==src under capture. ---- */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));
    CHECK(fdit_auto_balance_apply_rgb_f32(ip_buf, skin, prot, ip_buf, W, H, &sol, &t, nullptr) == 0, "graph eager ip");
    CU(cudaDeviceSynchronize());
    std::vector<float> h_ip_ref(img_n);
    CU(cudaMemcpy(h_ip_ref.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));

    /* Restore the pristine input before capture. */
    CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
    CU(cudaStreamSynchronize(stream));

    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_ip = fdit_auto_balance_apply_rgb_f32(ip_buf, skin, prot, ip_buf, W, H, &sol, &t, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap_ip == 0 && graph != nullptr, "graph capture ip rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int r = 1; r <= 5; ++r) {
        /* Restore pristine input per replay so the in-place kernel sees identical state. */
        CU(cudaMemcpyAsync(ip_buf, src, img_bytes, cudaMemcpyDeviceToDevice, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(h_rep.data(), ip_buf, img_bytes, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i) if (bits(h_rep[i]) != bits(h_ip_ref[i])) ++mism;
        CHECK(mism == 0, "graph ip replay bitwise identical to eager in-place");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    /* ---- (3) opacity == 0 fast path under capture (D2D memcpy node). ---- */
    FditAutoBalanceTargets t_op0 = t; t_op0.opacity = 0.0f;
    CU(cudaMemsetAsync(dst_e, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));
    CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, prot, dst_e, W, H, &sol, &t_op0, stream) == 0, "graph eager op0");
    CU(cudaStreamSynchronize(stream));
    std::vector<float> h_op0(img_n);
    CU(cudaMemcpy(h_op0.data(), dst_e, img_bytes, cudaMemcpyDeviceToHost));
    int op0_mism = 0;
    for (size_t i = 0; i < img_n; ++i) if (bits(h_op0[i]) != bits(h_src[i])) ++op0_mism;
    CHECK(op0_mism == 0, "graph op0 eager == src bits exactly");

    CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream));
    CU(cudaStreamSynchronize(stream));
    CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const int rc_cap_op0 = fdit_auto_balance_apply_rgb_f32(src, skin, prot, dst_g, W, H, &sol, &t_op0, stream);
    CU(cudaStreamEndCapture(stream, &graph));
    CHECK(rc_cap_op0 == 0 && graph != nullptr, "graph capture op0 rc==0");
    CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int r = 1; r <= 5; ++r) {
        CU(cudaMemsetAsync(dst_g, 0xFF, img_bytes, stream)); /* NaN poison before every replay */
        CU(cudaStreamSynchronize(stream));
        CU(cudaGraphLaunch(exec, stream));
        CU(cudaStreamSynchronize(stream));
        CU(cudaMemcpy(h_rep.data(), dst_g, img_bytes, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < img_n; ++i) if (bits(h_rep[i]) != bits(h_src[i])) ++mism;
        CHECK(mism == 0, "graph op0 replay == src bits exactly (poisoned)");
    }
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));

    std::printf("PASS graph_capture_replay\n");
    CU(cudaStreamDestroy(stream));
    CU(cudaFree(src)); CU(cudaFree(dst_e)); CU(cudaFree(dst_g)); CU(cudaFree(ip_buf));
    CU(cudaFree(skin)); CU(cudaFree(prot));
}

/* ------------------------------------------------------------------ */
/* Warm 3-cycle VRAM leak check: cudaMemGetInfo delta == 0 B.          */
/* ------------------------------------------------------------------ */

static void test_zero_leak() {
    const int W = 512, H = 384;
    const size_t img_n = (size_t)W * H * 3, plane_n = (size_t)W * H;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = plane_n * sizeof(float);

    std::vector<float> h_src(img_n), h_skin(plane_n), h_roi(plane_n);
    fill_lcg(h_src.data(), img_n, 91u);
    fill_lcg(h_skin.data(), plane_n, 92u);
    fill_lcg(h_roi.data(), plane_n, 93u);
    for (size_t i = 0; i < plane_n; ++i) { h_skin[i] = ((i % 3u) == 0u) ? 1.0f : 0.0f; h_roi[i] = ((i % 2u) == 0u) ? 1.0f : 0.0f; }

    float *src = nullptr, *dst = nullptr, *skin = nullptr, *roi = nullptr;
    CU(cudaMalloc(&src, img_bytes)); CU(cudaMalloc(&dst, img_bytes));
    CU(cudaMalloc(&skin, plane_bytes)); CU(cudaMalloc(&roi, plane_bytes));
    CU(cudaMemcpy(src, h_src.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(skin, h_skin.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(roi, h_roi.data(), plane_bytes, cudaMemcpyHostToDevice));

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    FditAutoBalanceSolution sol{};

    /* Warm BOTH paths once so the allocate-once pools exist before any delta check. */
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");
    CHECK(fdit_auto_balance_solve_f32(src, skin, roi, W, H, &t, &sol, nullptr) == 0, "leak warmup SoL solve");
    CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, nullptr, dst, W, H, &sol, &t, nullptr) == 0, "leak warmup SoL apply");
    setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1);
    CHECK(fdit_auto_balance_solve_f32(src, skin, roi, W, H, &t, &sol, nullptr) == 0, "leak warmup legacy solve");
    CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, nullptr, dst, W, H, &sol, &t, nullptr) == 0, "leak warmup legacy apply");
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");
    FditAutoBalanceTargets t_op0 = t; t_op0.opacity = 0.0f;
    CHECK(fdit_auto_balance_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &sol, &t_op0, nullptr) == 0, "leak warmup op0 apply");
    CU(cudaDeviceSynchronize());

    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_before = 0, total = 0;
        CU(cudaMemGetInfo(&free_before, &total));
        for (int i = 0; i < 3; ++i) { /* SoL solve + apply */
            CHECK(fdit_auto_balance_solve_f32(src, skin, roi, W, H, &t, &sol, nullptr) == 0, "leak cycle SoL solve");
            CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, nullptr, dst, W, H, &sol, &t, nullptr) == 0, "leak cycle SoL apply");
        }
        setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1);
        for (int i = 0; i < 3; ++i) { /* legacy solve + apply */
            CHECK(fdit_auto_balance_solve_f32(src, skin, roi, W, H, &t, &sol, nullptr) == 0, "leak cycle legacy solve");
            CHECK(fdit_auto_balance_apply_rgb_f32(src, skin, nullptr, dst, W, H, &sol, &t, nullptr) == 0, "leak cycle legacy apply");
        }
        unsetenv("FDIT_AUTO_BALANCE_LEGACY");
        for (int i = 0; i < 2; ++i) { /* D2D fast path */
            CHECK(fdit_auto_balance_apply_rgb_f32(src, nullptr, nullptr, dst, W, H, &sol, &t_op0, nullptr) == 0, "leak cycle op0 apply");
        }
        CU(cudaDeviceSynchronize());
        size_t free_after = 0;
        CU(cudaMemGetInfo(&free_after, &total));
        CHECK(free_after == free_before, "zero-leak: memGetInfo delta == 0");
        std::printf("INFO zero_leak cycle %d delta=%lld\n", cycle,
                    (long long)((long long)free_after - (long long)free_before));
    }

    std::printf("PASS zero_leak\n");
    CU(cudaFree(src)); CU(cudaFree(dst)); CU(cudaFree(skin)); CU(cudaFree(roi));
}

/* ------------------------------------------------------------------ */
/* Interleaved ABBA 26MP (6240x4160) benchmark: SoL vs legacy.         */
/* ------------------------------------------------------------------ */

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void test_bench_26mp() {
    const int W = 6240, H = 4160;
    const size_t N = (size_t)W * H;
    const size_t img_n = N * 3u;
    const size_t img_bytes = img_n * sizeof(float), plane_bytes = N * sizeof(float);

    float *d_rgb = nullptr, *d_skin = nullptr, *d_roi = nullptr, *d_dst = nullptr, *d_ip = nullptr;
    CU(cudaMalloc(&d_rgb, img_bytes)); CU(cudaMalloc(&d_skin, plane_bytes)); CU(cudaMalloc(&d_roi, plane_bytes));
    CU(cudaMalloc(&d_dst, img_bytes)); CU(cudaMalloc(&d_ip, img_bytes));

    /* Populate VRAM with a deterministic pattern (host vectors used ONLY for memcpy). */
    std::vector<float> host(N), rgb_h(img_n), skin_h(N), roi_h(N);
    for (size_t i = 0; i < N; ++i) {
        host[i] = static_cast<float>((i * 2654435761u) >> 9) * (1.0f / 8388608.0f); /* [0,1) */
        skin_h[i] = ((i / 211u) % 7u == 0u) ? 1.0f : 0.0f;
        roi_h[i] = ((i & 1u) == 0u) ? 1.0f : 0.0f; /* exactly 50% ROI */
    }
    for (size_t p = 0; p < N; ++p) {
        rgb_h[(size_t)3 * p + 0] = host[p];
        rgb_h[(size_t)3 * p + 1] = host[(p + 1u) % N];
        rgb_h[(size_t)3 * p + 2] = host[(p + 7u) % N];
    }
    CU(cudaMemcpy(d_rgb, rgb_h.data(), img_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_skin, skin_h.data(), plane_bytes, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_roi, roi_h.data(), plane_bytes, cudaMemcpyHostToDevice));

    FditAutoBalanceTargets t_srgb{}; fdit_auto_balance_default_targets(&t_srgb);          /* p=4, sRGB */
    FditAutoBalanceTargets t_lin = t_srgb; t_lin.input_is_linear = 1; t_lin.wb_p_norm = 3.5f; /* linear p=3.5 */

    /* Warm up BOTH paths once before any timing assertion. */
    FditAutoBalanceSolution sol_warm{};
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");
    CHECK(fdit_auto_balance_solve_f32(d_rgb, d_skin, d_roi, W, H, &t_srgb, &sol_warm, nullptr) == 0, "bench warmup SoL solve");
    CHECK(fdit_auto_balance_apply_rgb_f32(d_rgb, d_skin, nullptr, d_dst, W, H, &sol_warm, &t_srgb, nullptr) == 0, "bench warmup SoL apply");
    setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1);
    CHECK(fdit_auto_balance_solve_f32(d_rgb, d_skin, d_roi, W, H, &t_srgb, &sol_warm, nullptr) == 0, "bench warmup legacy solve");
    CHECK(fdit_auto_balance_apply_rgb_f32(d_rgb, d_skin, nullptr, d_dst, W, H, &sol_warm, &t_srgb, nullptr) == 0, "bench warmup legacy apply");
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");
    CU(cudaDeviceSynchronize());

    /* Solved params reused by the apply-only configs (identical math on both paths). */
    FditAutoBalanceSolution sol_srgb{}, sol_lin{};
    unsetenv("FDIT_AUTO_BALANCE_LEGACY");
    CHECK(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &t_srgb, &sol_srgb, nullptr) == 0, "bench pre-solve sRGB");
    CHECK(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &t_lin, &sol_lin, nullptr) == 0, "bench pre-solve linear");
    CU(cudaDeviceSynchronize());

    struct BenchCfg { const char* name; int kind; }; /* kind: 0=solve sRGB unmasked, 1=solve sRGB skin+ROI,
                                                     * 2=solve linear p3.5, 3=apply sRGB oop, 4=apply linear ip,
                                                     * 5=full solve+apply pair */
    const BenchCfg cfgs[] = {
        { "solve_srgb_p4_unmasked", 0 }, { "solve_srgb_p4_skin_roi", 1 }, { "solve_linear_p35", 2 },
        { "apply_srgb_oop", 3 }, { "apply_linear_inplace", 4 }, { "pair_solve_apply", 5 },
    };

    FditAutoBalanceSolution s_tmp{};
    for (const BenchCfg& bc : cfgs) {
        auto run_one = [&](bool legacy) -> double {
            if (legacy) setenv("FDIT_AUTO_BALANCE_LEGACY", "1", 1); else unsetenv("FDIT_AUTO_BALANCE_LEGACY");
            if (bc.kind == 4) { /* restore the in-place buffer OUTSIDE the timed window */
                CU(cudaMemcpyAsync(d_ip, d_rgb, img_bytes, cudaMemcpyDeviceToDevice, 0));
                CU(cudaStreamSynchronize(0));
            }
            const double t0 = now_ms();
            int rc = -1;
            switch (bc.kind) {
                case 0: rc = fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &t_srgb, &s_tmp, nullptr); break;
                case 1: rc = fdit_auto_balance_solve_f32(d_rgb, d_skin, d_roi, W, H, &t_srgb, &s_tmp, nullptr); break;
                case 2: rc = fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &t_lin, &s_tmp, nullptr); break;
                case 3: rc = fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &sol_srgb, &t_srgb, nullptr);
                          CU(cudaDeviceSynchronize()); break;
                case 4: rc = fdit_auto_balance_apply_rgb_f32(d_ip, nullptr, nullptr, d_ip, W, H, &sol_lin, &t_lin, nullptr);
                          CU(cudaDeviceSynchronize()); break;
                case 5: rc = fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &t_srgb, &s_tmp, nullptr);
                        if (rc == 0) rc = fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &s_tmp, &t_srgb, nullptr);
                        CU(cudaDeviceSynchronize()); break;
                default: break;
            }
            const double t1 = now_ms();
            CHECK(rc == 0, "bench run rc==0");
            return t1 - t0;
        };

        /* Interleaved ABBA: SoL, legacy, legacy, SoL — min per path. */
        const double s1 = run_one(false), l1 = run_one(true), l2 = run_one(true), s2 = run_one(false);
        const double sol_ms = std::min(s1, s2), leg_ms = std::min(l1, l2);

        std::printf("INFO bench26mp %s: SoL=%.3f ms legacy=%.3f ms speedup=%.3fx\n",
                    bc.name, sol_ms, leg_ms, leg_ms / sol_ms);
        /* Loose regression guard: SoL must not be dramatically slower than legacy. */
        CHECK(sol_ms <= leg_ms * 1.30f, "bench26mp SoL not a regression vs legacy");
    }

    std::printf("PASS bench_26mp\n");
    CU(cudaFree(d_rgb)); CU(cudaFree(d_skin)); CU(cudaFree(d_roi)); CU(cudaFree(d_dst)); CU(cudaFree(d_ip));
}

/* ------------------------------------------------------------------ */

int main() {
    test_env_semantics();
    test_ulp_bitwise();

    const int shapes[][2] = { { 1, 1 }, { 3, 2 }, { 7, 5 }, { 33, 19 }, { 127, 129 }, { 512, 384 } };
    uint32_t seed = 1000u;
    for (const auto& sh : shapes) {
        run_parity(sh[0], sh[1], seed++, false, false);
    }
    /* Unaligned (+4B offset) pointer variants -> scalar fallback path. */
    run_parity(33, 19, seed++, true, false);   /* unaligned src */
    run_parity(33, 19, seed++, false, true);   /* unaligned dst */
    run_parity(7, 5,  seed++, true, true);     /* both unaligned */

    test_solve_determinism();
    test_graph();
    test_zero_leak();
    test_bench_26mp();

    std::printf("RESULT: %d pass / %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
