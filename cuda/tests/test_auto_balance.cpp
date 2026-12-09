/* Ferrite-DiT Wave FD-W20b — standalone C++17 test for fdit_auto_balance (closed-loop auto-balance solver). */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_auto_balance.h"

#define CHECK_CUDA(x)                                                                              \
    do {                                                                                           \
        cudaError_t _e = (x);                                                                      \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static int g_failures = 0;
#define EXPECT(cond, msg)                                                                          \
    do {                                                                                           \
        if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_failures; } \
    } while (0)

static void upload(float* dev, const std::vector<float>& h) {
    CHECK_CUDA(cudaMemcpy(dev, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
}
static void download(std::vector<float>& h, const float* dev) {
    CHECK_CUDA(cudaMemcpy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
}

/* ---- FP64 CPU reference mirroring the device apply pipeline exactly ---- */
static double ref_sanitize(double v) { return std::isfinite(v) ? (v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v)) : 0.0; }

/* Exact sRGB transfer functions (IEC 61966-2-1), mirrored from the device helpers. */
static double ref_srgb_to_lin(double x) { return x <= 0.04045 ? x / 12.92 : std::pow((x + 0.055) / 1.055, 2.4); }
static double ref_lin_to_srgb(double x) { return x <= 0.0031308 ? x * 12.92 : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055; }

static void ref_apply_pixel(const float* src3, const float* skin_opt, const float* protect_opt, float out[3],
                            const float sc[3], float toe_offset, float skin_knee, float skin_ceil,
                            float protect_thresh, float opacity, int input_is_linear) {
    const double or_ = ref_sanitize(src3[0]), og_ = ref_sanitize(src3[1]), ob_ = ref_sanitize(src3[2]);

    /* Exact 0-ULP passthrough when protect >= thresh or opacity <= 0 (bit-copy of source). */
    const bool locked = (opacity <= 0.0f) || (protect_opt != nullptr && ref_sanitize(*protect_opt) >= protect_thresh);
    if (locked) { out[0] = src3[0]; out[1] = src3[1]; out[2] = src3[2]; return; }

    /* Mirror device: work in linear light when the caller declared an sRGB-domain input. */
    const double ir_ = input_is_linear ? or_ : ref_srgb_to_lin(or_);
    const double ig_ = input_is_linear ? og_ : ref_srgb_to_lin(og_);
    const double ib_ = input_is_linear ? ob_ : ref_srgb_to_lin(ob_);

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

    const double sm = (skin_opt != nullptr) ? ref_sanitize(*skin_opt) : 0.0;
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
    if (!input_is_linear) { r = ref_lin_to_srgb(r); g = ref_lin_to_srgb(g); b = ref_lin_to_srgb(b); }
    out[0] = static_cast<float>(r < 0.0 ? 0.0 : (r > 1.0 ? 1.0 : r));
    out[1] = static_cast<float>(g < 0.0 ? 0.0 : (g > 1.0 ? 1.0 : g));
    out[2] = static_cast<float>(b < 0.0 ? 0.0 : (b > 1.0 ? 1.0 : b));
}

/* Sorted-array quantile with linear interpolation over [q*(N-1)]. */
static double sorted_quantile(std::vector<float> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double pos = q * static_cast<double>(v.size() - 1u);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1u, v.size() - 1u);
    const double frac = pos - static_cast<double>(lo);
    return static_cast<double>(v[lo]) * (1.0 - frac) + static_cast<double>(v[hi]) * frac;
}

/* RMS of centered log channel means — multiplicative color-cast magnitude metric. */
static double cast_metric(const std::vector<float>& img, int npx) {
    double mean[3] = {0, 0, 0};
    for (int i = 0; i < npx; ++i) {
        mean[0] += img[(size_t)3 * i + 0];
        mean[1] += img[(size_t)3 * i + 1];
        mean[2] += img[(size_t)3 * i + 2];
    }
    for (int c = 0; c < 3; ++c) mean[c] /= static_cast<double>(npx);
    const double gm = std::cbrt(mean[0] * mean[1] * mean[2]);
    double dev[3], mu = 0.0;
    for (int c = 0; c < 3; ++c) { dev[c] = std::log(mean[c] / gm); mu += dev[c]; }
    mu /= 3.0;
    double acc = 0.0;
    for (int c = 0; c < 3; ++c) { const double d = dev[c] - mu; acc += d * d; }
    return std::sqrt(acc / 3.0);
}

/* Deterministic LCG noise source. */
static uint32_t g_lcg_state = 0x24FCE5A5u;
static float rnd() { g_lcg_state = g_lcg_state * 1664525u + 1013904223u; return static_cast<float>(g_lcg_state >> 8) * (1.0f / 16777216.0f); }

/* Build the color-cast + hazy-gray-veil synthetic scene: dark shadow cluster (~6% of pixels, L in [0, 0.03]),
 * bright midtone band, warm skin rectangle; then a multiplicative cast (1.15, 1.0, 0.88) and gray veil blend. */
static void build_scene(int w, int h, std::vector<float>& rgb, std::vector<float>& skin_mask) {
    rgb.assign((size_t)w * h * 3u, 0.0f);
    skin_mask.assign((size_t)w * h, 0.0f);
    g_lcg_state = 0x24FCE5A5u;
    const float cast[3] = {1.15f, 1.0f, 0.88f};
    const float veil[3] = {0.34f, 0.33f, 0.31f};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t p = (size_t)y * w + x;
            float base[3];
            const bool is_skin = (x >= w / 8 && x < w / 4 && y >= h / 8 && y < h / 3);
            if (is_skin) {
                const float n = rnd() * 0.05f;
                base[0] = std::min(1.0f, 0.82f + n); base[1] = std::min(1.0f, 0.66f + n); base[2] = std::min(1.0f, 0.56f + n);
                skin_mask[p] = 1.0f;
            } else {
                const float u = rnd();
                const float L = (u < 0.06f) ? (0.03f * rnd()) : (0.25f + 0.45f * rnd());
                base[0] = base[1] = base[2] = L;
            }
            for (int c = 0; c < 3; ++c) {
                /* cast -> clamp host-side to [0,1] -> gray veil blend (a=0.18) */
                float v = base[c] * cast[c];
                if (v > 1.0f) v = 1.0f;
                if (v < 0.0f) v = 0.0f;
                rgb[(size_t)3 * p + c] = v * 0.82f + 0.18f * veil[c];
            }
        }
    }
}

static FditAutoBalanceSolution identity_sol() {
    FditAutoBalanceSolution s{};
    s.wb_gain[0] = s.wb_gain[1] = s.wb_gain[2] = 1.0f;
    s.exposure_scale = 1.0f; s.toe_offset = -0.1f; s.skin_knee = 0.9f; s.skin_ceil = 0.95f;
    s.measured_p05 = s.measured_p50 = s.measured_p95_skin = 0.5f;
    s.valid_pixels = 64; s.skin_pixels = 0;
    return s;
}

static void test_structs_and_defaults() {
    EXPECT(sizeof(FditAutoBalanceTargets) == 48, "targets must be 48 bytes");
    EXPECT(sizeof(FditAutoBalanceSolution) == 48, "solution must be 48 bytes");

    FditAutoBalanceTargets t{};
    fdit_auto_balance_default_targets(&t);
    EXPECT(t.target_p05_luma == 0.008f && t.target_p50_luma == 0.42f && t.target_p95_skin == 0.74f, "default luma targets");
    EXPECT(t.wb_strength == 0.65f && t.wb_p_norm == 4.0f && t.max_ev_shift == 1.5f && t.max_wb_gain == 1.35f, "default WB/EV targets");
    EXPECT(t.protect_thresh == 0.999f && t.opacity == 1.0f && t.input_is_linear == 0, "default protect/opacity targets");
    EXPECT(t.reserved0 == 0 && t.reserved1 == 0, "reserved must default to 0");
    fdit_auto_balance_default_targets(nullptr); /* NULL-safe no-op — must not crash */
}

static void test_error_codes() {
    const int W = 8, H = 8, N = W * H;
    float *d_rgb = nullptr, *d_dst = nullptr, *d_skin = nullptr, *d_protect = nullptr, *d_big = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rgb, (size_t)N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, (size_t)N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_skin, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_protect, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_big, ((size_t)N * 3 + (size_t)N + 64u) * sizeof(float)));

    std::vector<float> h_rgb((size_t)N * 3);
    for (size_t i = 0; i < h_rgb.size(); ++i) h_rgb[i] = static_cast<float>((i * 37u) % 251u) / 250.0f;
    upload(d_rgb, h_rgb);

    FditAutoBalanceTargets td{}; fdit_auto_balance_default_targets(&td);
    FditAutoBalanceSolution sol{};

    /* solve: -1 pointer/layout errors */
    EXPECT(fdit_auto_balance_solve_f32(nullptr, nullptr, nullptr, W, H, &td, &sol, nullptr) == -1, "solve NULL rgb -> -1");
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, nullptr, &sol, nullptr) == -1, "solve NULL targets -> -1");
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &td, nullptr, nullptr) == -1, "solve NULL sol -> -1");
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, 0, H, &td, &sol, nullptr) == -1, "solve zero width -> -1");
    EXPECT(fdit_auto_balance_solve_f32(reinterpret_cast<const float*>(reinterpret_cast<const char*>(d_rgb) + 1), nullptr, nullptr, W, H, &td, &sol, nullptr) == -1, "solve misaligned rgb -> -1");

    /* solve: -2 value errors */
    FditAutoBalanceTargets tb = td; tb.reserved0 = 7;
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &tb, &sol, nullptr) == -2, "reserved!=0 -> -2");
    tb = td; tb.target_p50_luma = std::nanf("");
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &tb, &sol, nullptr) == -2, "NaN target -> -2");
    tb = td; tb.opacity = 1.2f;
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &tb, &sol, nullptr) == -2, "out-of-range opacity -> -2");
    tb = td; tb.wb_p_norm = 0.5f;
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &tb, &sol, nullptr) == -2, "bad p-norm -> -2");

    /* apply: -1 pointer/layout errors */
    const FditAutoBalanceSolution s_ok = identity_sol();
    EXPECT(fdit_auto_balance_apply_rgb_f32(nullptr, nullptr, nullptr, d_dst, W, H, &s_ok, &td, nullptr) == -1, "apply NULL src -> -1");
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, nullptr, W, H, &s_ok, &td, nullptr) == -1, "apply NULL dst -> -1");
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, nullptr, &td, nullptr) == -1, "apply NULL sol -> -1");
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &s_ok, nullptr, nullptr) == -1, "apply NULL targets -> -1");

    /* apply: -2 value errors */
    FditAutoBalanceSolution s_bad = s_ok; s_bad.wb_gain[1] = std::nanf("");
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &s_bad, &td, nullptr) == -2, "NaN sol gain -> -2");
    s_bad = s_ok; s_bad.exposure_scale = 0.0f;
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &s_bad, &td, nullptr) == -2, "zero exposure -> -2");
    s_bad = s_ok; s_bad.skin_ceil = s_bad.skin_knee;
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &s_bad, &td, nullptr) == -2, "ceil<=knee -> -2");

    /* dst aliasing a mask buffer is rejected (full or partial overlap). */
    {
        float* const d_skin_as_dst = d_skin;
        EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, d_skin, nullptr, d_skin_as_dst, W, H, &s_ok, &td, nullptr) == -1, "dst==skin rejected -> -1");
        float* const d_protect_as_dst = d_protect;
        EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, d_protect, d_protect_as_dst, W, H, &s_ok, &td, nullptr) == -1, "dst==protect rejected -> -1");
        float* const d_partial = reinterpret_cast<float*>(reinterpret_cast<char*>(d_big) + 4);
        EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, d_big, nullptr, d_partial, W, H, &s_ok, &td, nullptr) == -1, "partial overlap rejected -> -1");
        /* dst partially overlapping src itself is rejected (both directions). */
        float* const d_src_off = reinterpret_cast<float*>(reinterpret_cast<char*>(d_rgb) + 4);
        EXPECT(fdit_auto_balance_apply_rgb_f32(d_src_off, nullptr, nullptr, d_rgb, W, H, &s_ok, &td, nullptr) == -1, "dst partial-overlaps src -> -1");
        EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_src_off, W, H, &s_ok, &td, nullptr) == -1, "src partial-overlaps dst -> -1");
        /* in-place dst==src IS allowed and must succeed */
        EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_rgb, W, H, &s_ok, &td, nullptr) == 0, "in-place dst==src passes");
    }
    CHECK_CUDA(cudaFree(d_rgb)); CHECK_CUDA(cudaFree(d_dst)); CHECK_CUDA(cudaFree(d_skin));
    CHECK_CUDA(cudaFree(d_protect)); CHECK_CUDA(cudaFree(d_big));
}

static void test_closed_loop() {
    const int W = 512, H = 384, N = W * H;
    std::vector<float> rgb, skin;
    build_scene(W, H, rgb, skin);
    float *d_rgb = nullptr, *d_skin = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rgb, (size_t)N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_skin, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, (size_t)N * 3 * sizeof(float)));
    upload(d_rgb, rgb); upload(d_skin, skin);

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    t.wb_strength = 1.0f; t.target_p95_skin = 0.62f;
    FditAutoBalanceSolution s{};
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, d_skin, nullptr, W, H, &t, &s, nullptr) == 0, "closed-loop solve ok");
    EXPECT(s.valid_pixels == N && s.skin_pixels > 0, "solve pixel counts");
    const double gm = std::cbrt(static_cast<double>(s.wb_gain[0]) * s.wb_gain[1] * s.wb_gain[2]);
    EXPECT(std::fabs(gm - 1.0) < 1e-4, "wb geometric mean == 1");
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, d_skin, nullptr, d_dst, W, H, &s, &t, nullptr) == 0, "closed-loop apply ok");

    std::vector<float> out((size_t)N * 3); download(out, d_dst);
    /* Targets/solve operate in the linear-light domain (default targets: input_is_linear == 0), so
     * verify the closed-loop properties on linearized channels — same bounds as before. */
    std::vector<float> lin_out((size_t)N * 3), lin_in((size_t)N * 3);
    for (size_t k = 0; k < out.size(); ++k) lin_out[k] = static_cast<float>(ref_srgb_to_lin(out[k]));
    for (size_t k = 0; k < rgb.size(); ++k) lin_in[k] = static_cast<float>(ref_srgb_to_lin(rgb[k]));
    std::vector<float> lum((size_t)N), skin_lum; skin_lum.reserve((size_t)N);
    for (int i = 0; i < N; ++i) {
        const float y = static_cast<float>(0.2126 * lin_out[(size_t)3 * i] + 0.7152 * lin_out[(size_t)3 * i + 1] + 0.0722 * lin_out[(size_t)3 * i + 2]);
        lum[i] = y;
        if (skin[i] > 0.5f) skin_lum.push_back(y);
    }
    const double p05 = sorted_quantile(lum, 0.005);
    EXPECT(p05 >= 0.004 && p05 <= 0.02, "post-apply p0.5 within [0.004, 0.02]");
    const double pre = cast_metric(lin_in, N), post = cast_metric(lin_out, N);
    EXPECT(pre > 0.05, "input color cast measurable");
    EXPECT((pre - post) / pre > 0.6, "color cast reduced by > 60%");
    EXPECT(!skin_lum.empty(), "skin pixels present");
    EXPECT(sorted_quantile(skin_lum, 0.95) <= static_cast<double>(t.target_p95_skin) + 0.02, "skin p95 under ceiling");

    CHECK_CUDA(cudaFree(d_rgb)); CHECK_CUDA(cudaFree(d_skin)); CHECK_CUDA(cudaFree(d_dst));
}

static void test_parity_fp64() {
    const int W = 128, H = 96, N = W * H;
    std::vector<float> rgb((size_t)N * 3), skin((size_t)N), out((size_t)N * 3);
    g_lcg_state = 0xABCDEFu;
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = rnd();
    for (size_t i = 0; i < skin.size(); ++i) skin[i] = ((i % 3u) == 0u) ? 1.0f : 0.0f;
    rgb[0] = std::nanf(""); rgb[1] = INFINITY; rgb[2] = -INFINITY; rgb[3] = 1e38f; rgb[4] = -0.5f; rgb[5] = 1.7f;

    float *d_rgb = nullptr, *d_skin = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rgb, (size_t)N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_skin, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, (size_t)N * 3 * sizeof(float)));
    upload(d_rgb, rgb); upload(d_skin, skin);

    /* Verify FP64 reference parity in BOTH domains: lin=0 (sRGB in/out) and lin=1 (linear passthrough). */
    for (int lin = 0; lin <= 1; ++lin) {
        FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
        t.input_is_linear = lin;
        FditAutoBalanceSolution s{};
        EXPECT(fdit_auto_balance_solve_f32(d_rgb, d_skin, nullptr, W, H, &t, &s, nullptr) == 0, "parity solve ok");
        EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, d_skin, nullptr, d_dst, W, H, &s, &t, nullptr) == 0, "parity apply ok");
        download(out, d_dst);

        const float sc[3] = { s.wb_gain[0] * s.exposure_scale, s.wb_gain[1] * s.exposure_scale, s.wb_gain[2] * s.exposure_scale };
        float worst = 0.0f;
        for (int i = 0; i < N; ++i) {
            float ref[3];
            ref_apply_pixel(&rgb[(size_t)3 * i], &skin[i], nullptr, ref, sc, s.toe_offset, s.skin_knee, s.skin_ceil,
                            t.protect_thresh, t.opacity, lin);
            for (int c = 0; c < 3; ++c) worst = std::max(worst, std::fabs(ref[c] - out[(size_t)3 * i + c]));
        }
        EXPECT(worst <= 3e-5f, "FP64 CPU reference parity <= 3e-5 (both domains)");
    }

    CHECK_CUDA(cudaFree(d_rgb)); CHECK_CUDA(cudaFree(d_skin)); CHECK_CUDA(cudaFree(d_dst));
}

static void test_protect_lock_and_sanitize() {
    const int W = 8, H = 8, N = W * H;
    float *d_rgb = nullptr, *d_dst = nullptr, *d_protect = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rgb, (size_t)N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, (size_t)N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_protect, (size_t)N * sizeof(float)));

    std::vector<float> rgb((size_t)N * 3), prot((size_t)N), out((size_t)N * 3);
    g_lcg_state = 0x1234u;
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = rnd() * 0.9f;
    for (int i = 0; i < N; ++i) prot[i] = (i >= N / 2) ? 1.0f : 0.0f; /* second half protected */
    /* sanitize extremes in the unprotected half */
    rgb[0] = std::nanf(""); rgb[1] = INFINITY; rgb[2] = -INFINITY; rgb[3] = 1e38f; rgb[4] = -1e38f;
    upload(d_rgb, rgb); upload(d_protect, prot);

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    const FditAutoBalanceSolution s = identity_sol();
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, d_protect, d_dst, W, H, &s, &t, nullptr) == 0, "protect apply ok");
    download(out, d_dst);

    const uint32_t* src_bits = reinterpret_cast<const uint32_t*>(rgb.data());
    const uint32_t* dst_bits = reinterpret_cast<const uint32_t*>(out.data());
    bool any_changed = false;
    for (int i = 0; i < N; ++i) {
        if (prot[i] >= t.protect_thresh) {
            for (int c = 0; c < 3; ++c) EXPECT(dst_bits[(size_t)3 * i + c] == src_bits[(size_t)3 * i + c], "0-ULP protect passthrough bits");
        } else if (dst_bits[(size_t)3 * i] != src_bits[(size_t)3 * i]) any_changed = true;
        for (int c = 0; c < 3; ++c) EXPECT(!std::isnan(out[(size_t)3 * i + c]) && out[(size_t)3 * i + c] >= 0.0f && out[(size_t)3 * i + c] <= 1.0f, "sanitized output finite in [0,1]");
    }
    EXPECT(any_changed, "unprotected pixels actually processed");

    /* opacity <= 0 -> exact full passthrough bits */
    FditAutoBalanceTargets t0 = t; t0.opacity = 0.0f;
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &s, &t0, nullptr) == 0, "opacity-0 apply ok");
    download(out, d_dst);
    const uint32_t* out_bits = reinterpret_cast<const uint32_t*>(out.data());
    bool all_same = true;
    for (size_t k = 0; k < rgb.size(); ++k) all_same = all_same && (out_bits[k] == src_bits[k]);
    EXPECT(all_same, "opacity<=0 exact 0-ULP passthrough everywhere");

    /* solve on extreme-valued image must stay finite */
    FditAutoBalanceSolution sol{};
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, nullptr, nullptr, W, H, &t, &sol, nullptr) == 0, "sanitize solve ok");
    bool sol_finite = std::isfinite(sol.exposure_scale) && std::isfinite(sol.toe_offset) && std::isfinite(sol.skin_knee) && std::isfinite(sol.skin_ceil);
    for (int c = 0; c < 3; ++c) sol_finite = sol_finite && std::isfinite(sol.wb_gain[c]);
    EXPECT(sol_finite, "solved solution finite after NaN/Inf/1e38 inputs");

    CHECK_CUDA(cudaFree(d_rgb)); CHECK_CUDA(cudaFree(d_dst)); CHECK_CUDA(cudaFree(d_protect));
}

static void test_graph_capture_replay() {
    const int W = 64, H = 64, N = W * H;
    float *d_rgb = nullptr, *d_dst = nullptr, *d_eager = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rgb, (size_t)N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, (size_t)N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_eager, (size_t)N * 3 * sizeof(float)));

    std::vector<float> rgb((size_t)N * 3), out((size_t)N * 3), eager((size_t)N * 3);
    g_lcg_state = 0x9E37u;
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = rnd();
    upload(d_rgb, rgb);

    /* poison device output buffers with qNaN bit pattern before capture & replay */
    std::vector<uint32_t> poison((size_t)N * 3, 0x7FC00001u);
    CHECK_CUDA(cudaMemcpy(d_dst, poison.data(), poison.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_eager, poison.data(), poison.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    const FditAutoBalanceSolution s = identity_sol();

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    /* eager reference run */
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_eager, W, H, &s, &t, stream) == 0, "eager apply ok");
    CHECK_CUDA(cudaStreamSynchronize(stream));

    /* capture + replay */
    CHECK_CUDA(cudaMemsetAsync(d_dst, 0, (size_t)N * 3 * sizeof(float), stream));
    CHECK_CUDA(cudaMemcpy(d_dst, poison.data(), poison.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const int rc_cap = fdit_auto_balance_apply_rgb_f32(d_rgb, nullptr, nullptr, d_dst, W, H, &s, &t, stream);
    cudaGraph_t graph = nullptr;
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    EXPECT(rc_cap == 0, "capture-time apply returns 0");
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    download(out, d_dst); download(eager, d_eager);
    const uint32_t* ob = reinterpret_cast<const uint32_t*>(out.data());
    const uint32_t* eb = reinterpret_cast<const uint32_t*>(eager.data());
    bool no_poison = true, bitwise_equal = true;
    for (size_t k = 0; k < out.size(); ++k) {
        no_poison = no_poison && (ob[k] != 0x7FC00001u);
        bitwise_equal = bitwise_equal && (ob[k] == eb[k]);
        EXPECT(!std::isnan(out[k]), "graph replay output never NaN-poisoned");
    }
    EXPECT(no_poison, "qNaN poison fully overwritten by graph replay");
    EXPECT(bitwise_equal, "graph replay bitwise equals eager run");

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_rgb)); CHECK_CUDA(cudaFree(d_dst)); CHECK_CUDA(cudaFree(d_eager));
}

static void test_benchmark_26mp_and_leak() {
    const int W = 6240, H = 4160;
    const size_t N = (size_t)W * H;
    float *d_rgb = nullptr, *d_skin = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rgb, N * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_skin, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, N * 3 * sizeof(float)));

    /* populate VRAM with a deterministic pattern */
    std::vector<float> host(N), skin_h(N);
    for (size_t i = 0; i < N; ++i) {
        host[i] = static_cast<float>((i * 2654435761u) >> 9) * (1.0f / 8388608.0f); /* [0,1) */
        skin_h[i] = ((i / 211u) % 7u == 0u) ? 1.0f : 0.0f;
    }
    std::vector<float> rgb_h(N * 3);
    for (size_t p = 0; p < N; ++p) {
        rgb_h[(size_t)3 * p + 0] = host[p];
        rgb_h[(size_t)3 * p + 1] = host[(p + 1u) % N];
        rgb_h[(size_t)3 * p + 2] = host[(p + 7u) % N];
    }
    upload(d_rgb, rgb_h); upload(d_skin, skin_h);

    FditAutoBalanceTargets t{}; fdit_auto_balance_default_targets(&t);
    FditAutoBalanceSolution s{};

    /* warm up once before any timing/leak assertions */
    EXPECT(fdit_auto_balance_solve_f32(d_rgb, d_skin, nullptr, W, H, &t, &s, nullptr) == 0, "26MP solve warm-up ok");
    EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, d_skin, nullptr, d_dst, W, H, &s, &t, nullptr) == 0, "26MP apply warm-up ok");
    CHECK_CUDA(cudaDeviceSynchronize()); /* drain the async warm-up apply before timing the isolated solve */

    auto t0 = std::chrono::steady_clock::now();
    const int rc_s = fdit_auto_balance_solve_f32(d_rgb, d_skin, nullptr, W, H, &t, &s, nullptr);
    auto t1 = std::chrono::steady_clock::now();
    const double ms_solve = std::chrono::duration<double, std::milli>(t1 - t0).count();
    EXPECT(rc_s == 0 && ms_solve < 3.0, "26MP solve < 3 ms");

    t0 = std::chrono::steady_clock::now();
    const int rc_a = fdit_auto_balance_apply_rgb_f32(d_rgb, d_skin, nullptr, d_dst, W, H, &s, &t, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    t1 = std::chrono::steady_clock::now();
    const double ms_apply = std::chrono::duration<double, std::milli>(t1 - t0).count();
    EXPECT(rc_a == 0 && ms_apply < 3.0, "26MP apply < 3 ms");

    /* 3 repeated cycles: cudaMemGetInfo delta must be exactly 0 (no VRAM leak) */
    for (int cycle = 0; cycle < 3; ++cycle) {
        size_t free_before = 0, total = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_before, &total));
        EXPECT(fdit_auto_balance_solve_f32(d_rgb, d_skin, nullptr, W, H, &t, &s, nullptr) == 0, "leak-cycle solve ok");
        EXPECT(fdit_auto_balance_apply_rgb_f32(d_rgb, d_skin, nullptr, d_dst, W, H, &s, &t, nullptr) == 0, "leak-cycle apply ok");
        CHECK_CUDA(cudaDeviceSynchronize());
        size_t free_after = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_after, &total));
        EXPECT(free_after - free_before == 0u, "zero VRAM leak across cycle");
    }

    std::printf("[auto-balance] 26MP solve %.3f ms | apply %.3f ms\n", ms_solve, ms_apply);
    CHECK_CUDA(cudaFree(d_rgb)); CHECK_CUDA(cudaFree(d_skin)); CHECK_CUDA(cudaFree(d_dst));
}

int main() {
    test_structs_and_defaults();
    test_error_codes();
    test_closed_loop();
    test_parity_fp64();
    test_protect_lock_and_sanitize();
    test_graph_capture_replay();
    test_benchmark_26mp_and_leak();
    if (g_failures == 0) {
        std::printf("fdit_auto_balance: ALL TESTS PASSED\n");
        return 0;
    }
    std::printf("fdit_auto_balance: %d FAILURE(S)\n", g_failures);
    return 1;
}
