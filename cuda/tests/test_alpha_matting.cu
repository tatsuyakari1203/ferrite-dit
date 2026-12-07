/*
 * FM-36 E1-c Standalone Unit, Parity, CUDA-Graph, VRAM-Leak & Latency Test Suite
 * for cuda/src/fdit_alpha_decoder.cu:
 *   1. Germer 2020 (arXiv:2006.14970) Fast Multi-Level Foreground Estimation (MLFE)
 *   2. He 2013 Exact 3x3 Color Guided Filter alpha edge refiner
 *   3. Upgraded fdit_alpha_defringe_f16 (physical unmixing + overhang backward compat)
 *   4. AlphaAnything FP16 NHWC Tensor Core decoder (odd dims, generic attention_heads,
 *      VRAM leak, 512^2 & 1024^2 latency)
 */
#include "fdit_alpha_decoder.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK_CUDA(expr) do {                                                        \
    cudaError_t _e = (expr);                                                         \
    if (_e != cudaSuccess) {                                                         \
        std::fprintf(stderr, "CUDA FAIL %s:%d: %s (%s)\n",                           \
                     __FILE__, __LINE__, #expr, cudaGetErrorString(_e));             \
        std::exit(2);                                                                \
    }                                                                                \
} while (0)

#define EXPECT_TRUE(cond, name) do {                                                 \
    if (cond) {                                                                      \
        ++g_pass;                                                                    \
    } else {                                                                         \
        ++g_fail;                                                                    \
        std::fprintf(stderr, "[FAIL] %s (line %d): %s\n", (name), __LINE__, #cond);  \
    }                                                                                \
} while (0)

static inline float srgb_to_lin_cpu(float c) {
    c = std::max(0.0f, std::min(1.0f, c));
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

static inline float lin_to_srgb_cpu(float c) {
    c = std::max(0.0f, std::min(1.0f, c));
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

static inline uint16_t f2h(float v) {
    __half_raw r = __float2half_rn(v);
    return r.x;
}

static inline float h2f(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand01(uint32_t& s) {
    return static_cast<float>(xorshift32(s) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

static float median_ms(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/* ---- 1. API Guards & NaN/Inf Safety ---- */
static void test_api_guards() {
    std::printf("=== 1. API Guards & NaN/Inf Safety ===\n");
    fdit_alpha_foreground_ml_default_config(nullptr);
    FditForegroundMlConfig def_cfg{};
    fdit_alpha_foreground_ml_default_config(&def_cfg);
    EXPECT_TRUE(def_cfg.input_is_srgb == 1, "def_cfg.input_is_srgb");
    EXPECT_TRUE(def_cfg.reg_eps > 0.0f && def_cfg.reg_eps < 1e-3f, "def_cfg.reg_eps");
    EXPECT_TRUE(def_cfg.grad_weight == 1.0f, "def_cfg.grad_weight");
    EXPECT_TRUE(def_cfg.solid_thresh > 0.99f && def_cfg.solid_thresh <= 1.0f, "def_cfg.solid_thresh");
    EXPECT_TRUE(def_cfg.n_small_iters == 16 && def_cfg.n_big_iters == 2, "def_cfg.iters");
    EXPECT_TRUE(def_cfg.small_size == 32 && def_cfg.sor_omega == 1.0f, "def_cfg.small_omega");

    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_ws_bytes(0, 16) == 0, "ml_ws(0,16)==0");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_ws_bytes(-4, 16) == 0, "ml_ws(-4,16)==0");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_ws_bytes(32769, 1) == 0, "ml_ws(32769,1)==0");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_ws_bytes(1, 32769) == 0, "ml_ws(1,32769)==0");
    EXPECT_TRUE(fdit_alpha_guided_refine_ws_bytes(0, 16) == 0, "gf_ws(0,16)==0");
    EXPECT_TRUE(fdit_alpha_guided_refine_ws_bytes(16, -1) == 0, "gf_ws(16,-1)==0");
    EXPECT_TRUE(fdit_alpha_guided_refine_ws_bytes(32769, 1) == 0, "gf_ws(32769,1)==0");

    const int32_t W = 32, H = 24;
    const size_t ml_ws = fdit_alpha_estimate_foreground_ml_ws_bytes(W, H);
    const size_t gf_ws = fdit_alpha_guided_refine_ws_bytes(W, H);
    EXPECT_TRUE(ml_ws > 0 && (ml_ws & 15u) == 0u, "ml_ws_aligned16");
    EXPECT_TRUE(gf_ws > 0 && (gf_ws & 15u) == 0u, "gf_ws_aligned16");

    uint8_t* d_buf = nullptr;
    const size_t total_b = std::max(ml_ws, gf_ws) + 65536u;
    CHECK_CUDA(cudaMalloc(&d_buf, total_b));
    CHECK_CUDA(cudaMemset(d_buf, 0, total_b));

    uint8_t* d_in  = d_buf;
    uint8_t* d_out = d_buf + 16384u;
    uint8_t* d_bg  = d_buf + 32768u;
    uint8_t* d_ws  = d_buf + 49152u;

    /* MLFE guard checks */
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(nullptr, d_out, nullptr, W, H, nullptr, nullptr, 0, nullptr) < 0, "ml_null_in");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, nullptr, nullptr, W, H, nullptr, nullptr, 0, nullptr) < 0, "ml_null_out");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, 0, H, nullptr, nullptr, 0, nullptr) < 0, "ml_w0");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, 32769, nullptr, nullptr, 0, nullptr) < 0, "ml_h_big");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in + 1, d_out, nullptr, W, H, nullptr, nullptr, 0, nullptr) < 0, "ml_unalign_in");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out + 1, nullptr, W, H, nullptr, nullptr, 0, nullptr) < 0, "ml_unalign_out");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, d_bg + 1, W, H, nullptr, nullptr, 0, nullptr) < 0, "ml_unalign_bg");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, nullptr, d_ws + 4, ml_ws, nullptr) < 0, "ml_unalign_ws");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, nullptr, d_ws, ml_ws - 16, nullptr) < 0, "ml_small_ws");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, nullptr, d_ws, 0, nullptr) < 0, "ml_zero_ws");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_in + 16, nullptr, W, H, nullptr, nullptr, 0, nullptr) < 0, "ml_overlap_inout");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, d_out + 16, W, H, nullptr, nullptr, 0, nullptr) < 0, "ml_overlap_outbg");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, d_in + 16, W, H, nullptr, nullptr, 0, nullptr) < 0, "ml_overlap_inbg");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, nullptr, d_in, ml_ws, nullptr) < 0, "ml_overlap_inws");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, nullptr, d_out, ml_ws, nullptr) < 0, "ml_overlap_outws");
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, d_bg, W, H, nullptr, d_bg, ml_ws, nullptr) < 0, "ml_overlap_bgws");

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    auto bad_cfg = [&](auto mutate, const char* label) {
        FditForegroundMlConfig c = def_cfg;
        mutate(c);
        EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, &c, d_ws, ml_ws, nullptr) < 0, label);
    };
    bad_cfg([](auto& c) { c.reg_eps = 0.0f; }, "cfg_eps_0");
    bad_cfg([&](auto& c) { c.reg_eps = qnan; }, "cfg_eps_nan");
    bad_cfg([&](auto& c) { c.reg_eps = pinf; }, "cfg_eps_inf");
    bad_cfg([](auto& c) { c.grad_weight = -0.1f; }, "cfg_gw_neg");
    bad_cfg([&](auto& c) { c.grad_weight = qnan; }, "cfg_gw_nan");
    bad_cfg([](auto& c) { c.solid_thresh = 0.0f; }, "cfg_solid_0");
    bad_cfg([](auto& c) { c.solid_thresh = 1.01f; }, "cfg_solid_gt1");
    bad_cfg([&](auto& c) { c.solid_thresh = qnan; }, "cfg_solid_nan");
    bad_cfg([](auto& c) { c.n_small_iters = 0; }, "cfg_nsmall_0");
    bad_cfg([](auto& c) { c.n_small_iters = 65; }, "cfg_nsmall_65");
    bad_cfg([](auto& c) { c.n_big_iters = 0; }, "cfg_nbig_0");
    bad_cfg([](auto& c) { c.n_big_iters = 33; }, "cfg_nbig_33");
    bad_cfg([](auto& c) { c.small_size = 3; }, "cfg_ssize_3");
    bad_cfg([](auto& c) { c.small_size = 257; }, "cfg_ssize_257");
    bad_cfg([](auto& c) { c.sor_omega = 0.49f; }, "cfg_omega_lo");
    bad_cfg([](auto& c) { c.sor_omega = 1.51f; }, "cfg_omega_hi");
    bad_cfg([&](auto& c) { c.sor_omega = qnan; }, "cfg_omega_nan");

    /* Guided filter guard checks */
    float* fa_in  = reinterpret_cast<float*>(d_out);
    float* fa_out = reinterpret_cast<float*>(d_bg);
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(nullptr, fa_in, fa_out, W, H, 3, 4, 1e-3f, 0, nullptr, 0, nullptr) < 0, "gf_null_guide");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, nullptr, fa_out, W, H, 3, 4, 1e-3f, 0, nullptr, 0, nullptr) < 0, "gf_null_in");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, nullptr, W, H, 3, 4, 1e-3f, 0, nullptr, 0, nullptr) < 0, "gf_null_out");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 2, 4, 1e-3f, 0, nullptr, 0, nullptr) < 0, "gf_ch2");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 5, 4, 1e-3f, 0, nullptr, 0, nullptr) < 0, "gf_ch5");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 3, 0, 1e-3f, 0, nullptr, 0, nullptr) < 0, "gf_r0");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 3, 65, 1e-3f, 0, nullptr, 0, nullptr) < 0, "gf_r65");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 3, 4, 0.0f, 0, nullptr, 0, nullptr) < 0, "gf_eps0");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 3, 4, qnan, 0, nullptr, 0, nullptr) < 0, "gf_eps_nan");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 3, 4, 1e-3f, 0, d_ws + 4, gf_ws, nullptr) < 0, "gf_unalign_ws");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 3, 4, 1e-3f, 0, d_ws, gf_ws - 16, nullptr) < 0, "gf_small_ws");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_in + 1, W, H, 3, 4, 1e-3f, 0, d_ws, gf_ws, nullptr) < 0, "gf_overlap_inout");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, reinterpret_cast<float*>(d_in), W, H, 3, 4, 1e-3f, 0, d_ws, gf_ws, nullptr) < 0, "gf_overlap_guideout");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 3, 4, 1e-3f, 0, d_out, gf_ws, nullptr) < 0, "gf_overlap_inws");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 3, 4, 1e-3f, 0, d_bg, gf_ws, nullptr) < 0, "gf_overlap_outws");

    /* Defringe guards */
    EXPECT_TRUE(fdit_alpha_defringe_f16(nullptr, d_out, W, H, 0.95f, 4, nullptr) < 0, "df_null_in");
    EXPECT_TRUE(fdit_alpha_defringe_f16(d_in + 1, d_out, W, H, 0.95f, 0, nullptr) < 0, "df_unalign_it0");
    EXPECT_TRUE(fdit_alpha_defringe_f16(d_in, d_out + 1, W, H, 0.95f, 4, nullptr) < 0, "df_unalign_out");
    EXPECT_TRUE(fdit_alpha_defringe_f16(d_in, d_out, W, H, 0.95f, -1, nullptr) < 0, "df_it_neg");
    EXPECT_TRUE(fdit_alpha_defringe_f16(d_in, d_out, W, H, 0.95f, 65, nullptr) < 0, "df_it_65");
    EXPECT_TRUE(fdit_alpha_defringe_f16(d_in, d_in + 8, W, H, 0.95f, 4, nullptr) < 0, "df_overlap");

    /* NaN / +Inf / -Inf input pixels -> finite [0, 1] output */
    std::vector<uint16_t> h_rgba(static_cast<size_t>(W) * H * 4);
    for (int i = 0; i < W * H; ++i) {
        h_rgba[i * 4 + 0] = f2h(0.4f);
        h_rgba[i * 4 + 1] = f2h(0.5f);
        h_rgba[i * 4 + 2] = f2h(0.6f);
        h_rgba[i * 4 + 3] = f2h(0.5f);
    }
    const uint16_t h_nan = 0x7E00u, h_pinf = 0x7C00u, h_ninf = 0xFC00u;
    h_rgba[0 * 4 + 0] = h_nan;  h_rgba[0 * 4 + 3] = f2h(0.4f);
    h_rgba[1 * 4 + 1] = h_pinf; h_rgba[1 * 4 + 3] = f2h(0.4f);
    h_rgba[2 * 4 + 2] = h_ninf; h_rgba[2 * 4 + 3] = f2h(0.4f);
    h_rgba[3 * 4 + 3] = h_nan;
    h_rgba[4 * 4 + 3] = h_pinf;
    h_rgba[5 * 4 + 3] = h_ninf;
    /* Solid pixel keeps 0-ULP RGB by contract, so keep NaN on semi-transparent pixels and check all non-solid */
    CHECK_CUDA(cudaMemcpy(d_in, h_rgba.data(), h_rgba.size() * 2, cudaMemcpyHostToDevice));
    for (int srgb = 0; srgb <= 1; ++srgb) {
        FditForegroundMlConfig c = def_cfg;
        c.input_is_srgb = srgb;
        EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, d_bg, W, H, &c, d_ws, ml_ws, nullptr) == 0,
                    srgb ? "ml_nan_srgb_rc" : "ml_nan_lin_rc");
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> ho(h_rgba.size()), hb(static_cast<size_t>(W) * H * 3);
        CHECK_CUDA(cudaMemcpy(ho.data(), d_out, ho.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hb.data(), d_bg, hb.size() * 2, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int i = 0; i < W * H; ++i) {
            if (ho[i * 4 + 3] != h_rgba[i * 4 + 3]) ok = false; /* 0-ULP alpha */
            for (int k = 0; k < 3; ++k) {
                float fv = h2f(ho[i * 4 + k]);
                float bv = h2f(hb[i * 3 + k]);
                if (!std::isfinite(fv) || fv < 0.0f || fv > 1.0f ||
                    !std::isfinite(bv) || bv < 0.0f || bv > 1.0f) ok = false;
            }
        }
        EXPECT_TRUE(ok, srgb ? "ml_nan_srgb_finite" : "ml_nan_lin_finite");
    }

    /* Guided filter with NaN/Inf in guide and alpha */
    std::vector<float> h_a(static_cast<size_t>(W) * H, 0.5f);
    h_a[0] = qnan; h_a[7] = pinf; h_a[11] = -pinf;
    CHECK_CUDA(cudaMemcpy(fa_in, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice));
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, fa_in, fa_out, W, H, 4, 4, 1e-3f, 1, d_ws, gf_ws, nullptr) == 0, "gf_nan_rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> h_ao(h_a.size());
    CHECK_CUDA(cudaMemcpy(h_ao.data(), fa_out, h_ao.size() * 4, cudaMemcpyDeviceToHost));
    bool gf_ok = true;
    for (float v : h_ao) {
        if (!std::isfinite(v) || v < 0.0f || v > 1.0f) gf_ok = false;
    }
    EXPECT_TRUE(gf_ok, "gf_nan_finite");

    CHECK_CUDA(cudaFree(d_buf));
    std::printf("  [OK] API guards & NaN/Inf checked\n");
}

/* ---- 2. Germer 2020 MLFE Physical Unmixing & Invariants ---- */
static void test_mlfe_physics() {
    std::printf("=== 2. Germer 2020 MLFE Physics, Reach, Translucency & 0-ULP ===\n");

    auto run_case = [&](int W, int H, int srgb,
                        auto fill_fn,
                        double max_f_tol, double max_b_tol,
                        const char* name) {
        std::vector<uint16_t> h_in(static_cast<size_t>(W) * H * 4);
        std::vector<float> gt_f(static_cast<size_t>(W) * H * 3);
        std::vector<float> gt_b(static_cast<size_t>(W) * H * 3);
        std::vector<float> gt_a(static_cast<size_t>(W) * H);
        fill_fn(h_in, gt_f, gt_b, gt_a);

        const size_t n_px = static_cast<size_t>(W) * H;
        const size_t ws_b = fdit_alpha_estimate_foreground_ml_ws_bytes(W, H);
        uint16_t *d_in = nullptr, *d_out = nullptr, *d_inp = nullptr, *d_bg = nullptr;
        void* d_ws = nullptr;
        CHECK_CUDA(cudaMalloc(&d_in,  n_px * 8));
        CHECK_CUDA(cudaMalloc(&d_out, n_px * 8));
        CHECK_CUDA(cudaMalloc(&d_inp, n_px * 8));
        CHECK_CUDA(cudaMalloc(&d_bg,  n_px * 6));
        CHECK_CUDA(cudaMalloc(&d_ws,  ws_b));
        CHECK_CUDA(cudaMemcpy(d_in,  h_in.data(), n_px * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_inp, h_in.data(), n_px * 8, cudaMemcpyHostToDevice));

        FditForegroundMlConfig cfg{};
        fdit_alpha_foreground_ml_default_config(&cfg);
        cfg.input_is_srgb = srgb;

        EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, d_bg, W, H, &cfg, d_ws, ws_b, nullptr) == 0, name);
        EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_inp, d_inp, nullptr, W, H, &cfg, d_ws, ws_b, nullptr) == 0, name);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> h_out(n_px * 4), h_inp(n_px * 4), h_bg(n_px * 3);
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, n_px * 8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_inp.data(), d_inp, n_px * 8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_bg.data(),  d_bg,  n_px * 6, cudaMemcpyDeviceToHost));

        EXPECT_TRUE(std::memcmp(h_out.data(), h_inp.data(), n_px * 8) == 0, "ml_inplace_eq_oop");

        bool alpha_exact = true, solid_exact = true;
        double max_f_err = 0.0, mean_f_err = 0.0, max_raw_err = 0.0, max_b_err = 0.0;
        int semi_cnt = 0;
        for (size_t i = 0; i < n_px; ++i) {
            if (h_out[i * 4 + 3] != h_in[i * 4 + 3]) alpha_exact = false;
            const float a = h2f(h_in[i * 4 + 3]);
            if (a >= cfg.solid_thresh) {
                for (int k = 0; k < 3; ++k) {
                    if (h_out[i * 4 + k] != h_in[i * 4 + k]) solid_exact = false;
                }
            }
            if (a >= 0.05f && a <= 0.95f) {
                for (int k = 0; k < 3; ++k) {
                    double ef = std::abs(h2f(h_out[i * 4 + k]) - gt_f[i * 3 + k]);
                    double er = std::abs(h2f(h_in[i * 4 + k])  - gt_f[i * 3 + k]);
                    double eb = std::abs(h2f(h_bg[i * 3 + k])  - gt_b[i * 3 + k]);
                    max_f_err = std::max(max_f_err, ef);
                    max_raw_err = std::max(max_raw_err, er);
                    max_b_err = std::max(max_b_err, eb);
                    mean_f_err += ef;
                }
                ++semi_cnt;
            }
        }
        mean_f_err /= std::max(1, semi_cnt * 3);
        std::printf("  %-26s semi=%d  raw_max=%.4f -> mlfe_max=%.5f (mean=%.5f)  bg_max=%.5f\n",
                    name, semi_cnt, max_raw_err, max_f_err, mean_f_err, max_b_err);
        EXPECT_TRUE(alpha_exact, "ml_alpha_0ulp");
        EXPECT_TRUE(solid_exact, "ml_solid_0ulp");
        EXPECT_TRUE(max_f_err <= max_f_tol, name);
        EXPECT_TRUE(max_b_err <= max_b_tol, name);

        CHECK_CUDA(cudaFree(d_in));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_inp));
        CHECK_CUDA(cudaFree(d_bg));
        CHECK_CUDA(cudaFree(d_ws));
    };

    /* Case A: Red over dark wood, 24-px ramp, linear */
    run_case(128, 96, 0, [](auto& in, auto& gf, auto& gb, auto& ga) {
        const float F[3] = {0.90f, 0.15f, 0.10f};
        const float B[3] = {0.15f, 0.07f, 0.03f};
        for (int y = 0; y < 96; ++y) {
            for (int x = 0; x < 128; ++x) {
                float a = std::max(0.0f, std::min(1.0f, (76.0f - static_cast<float>(x)) / 24.0f));
                size_t i = static_cast<size_t>(y) * 128 + x;
                ga[i] = a;
                for (int k = 0; k < 3; ++k) {
                    gf[i * 3 + k] = F[k];
                    gb[i * 3 + k] = B[k];
                    in[i * 4 + k] = f2h(a * F[k] + (1.0f - a) * B[k]);
                }
                in[i * 4 + 3] = f2h(a);
            }
        }
    }, 0.008, 0.008, "A_red_on_wood_lin");

    /* Case B: Dark hair over bright window, sRGB linear-light physics */
    run_case(128, 96, 1, [](auto& in, auto& gf, auto& gb, auto& ga) {
        const float Fs[3] = {0.14f, 0.09f, 0.06f};
        const float Bs[3] = {0.97f, 0.98f, 1.00f};
        float Fl[3], Bl[3];
        for (int k = 0; k < 3; ++k) { Fl[k] = srgb_to_lin_cpu(Fs[k]); Bl[k] = srgb_to_lin_cpu(Bs[k]); }
        for (int y = 0; y < 96; ++y) {
            for (int x = 0; x < 128; ++x) {
                float dx = static_cast<float>(x - 64);
                float dy = static_cast<float>(y - 48);
                float r = std::sqrt(dx * dx + dy * dy);
                float a = std::max(0.0f, std::min(1.0f, (36.0f - r) / 16.0f));
                size_t i = static_cast<size_t>(y) * 128 + x;
                ga[i] = a;
                for (int k = 0; k < 3; ++k) {
                    gf[i * 3 + k] = Fs[k];
                    gb[i * 3 + k] = Bs[k];
                    float il = a * Fl[k] + (1.0f - a) * Bl[k];
                    in[i * 4 + k] = f2h(lin_to_srgb_cpu(il));
                }
                in[i * 4 + 3] = f2h(a);
            }
        }
    }, 0.015, 0.015, "B_dark_hair_window_srgb");

    /* Case C: Wide 48-px bokeh fringe (6x beyond old 8-px reach!) */
    run_case(192, 128, 0, [](auto& in, auto& gf, auto& gb, auto& ga) {
        const float F[3] = {0.82f, 0.62f, 0.45f};
        const float B[3] = {0.06f, 0.14f, 0.28f};
        for (int y = 0; y < 128; ++y) {
            for (int x = 0; x < 192; ++x) {
                float a = std::max(0.0f, std::min(1.0f, (120.0f - static_cast<float>(x)) / 48.0f));
                size_t i = static_cast<size_t>(y) * 192 + x;
                ga[i] = a;
                for (int k = 0; k < 3; ++k) {
                    gf[i * 3 + k] = F[k];
                    gb[i * 3 + k] = B[k];
                    in[i * 4 + k] = f2h(a * F[k] + (1.0f - a) * B[k]);
                }
                in[i * 4 + 3] = f2h(a);
            }
        }
    }, 0.012, 0.012, "C_wide_48px_bokeh");

    /* Case D: Translucent cyan glass panel (a=0.35) over warm orange background */
    run_case(128, 128, 0, [](auto& in, auto& gf, auto& gb, auto& ga) {
        const float F[3] = {0.15f, 0.85f, 0.92f};
        const float B[3] = {0.95f, 0.45f, 0.10f};
        for (int y = 0; y < 128; ++y) {
            for (int x = 0; x < 128; ++x) {
                float a = 0.0f;
                bool in_outer = (x >= 28 && x < 100 && y >= 28 && y < 100);
                bool in_inner = (x >= 38 && x < 90  && y >= 38 && y < 90);
                if (in_inner) a = 0.35f;
                else if (in_outer) a = 1.0f;
                size_t i = static_cast<size_t>(y) * 128 + x;
                ga[i] = a;
                for (int k = 0; k < 3; ++k) {
                    gf[i * 3 + k] = F[k];
                    gb[i * 3 + k] = B[k];
                    in[i * 4 + k] = f2h(a * F[k] + (1.0f - a) * B[k]);
                }
                in[i * 4 + 3] = f2h(a);
            }
        }
    }, 0.015, 0.015, "D_translucent_glass_035");

    /* Case E: Odd & tiny dimensions */
    const int dims[][2] = {{1, 1}, {2, 1}, {1, 3}, {7, 5}, {37, 29}, {65, 33}};
    for (auto& d : dims) {
        int W = d[0], H = d[1];
        size_t n = static_cast<size_t>(W) * H;
        std::vector<uint16_t> h(n * 4, f2h(0.5f));
        uint16_t* dp = nullptr;
        CHECK_CUDA(cudaMalloc(&dp, n * 8));
        CHECK_CUDA(cudaMemcpy(dp, h.data(), n * 8, cudaMemcpyHostToDevice));
        int rc = fdit_alpha_estimate_foreground_ml_f16(dp, dp, nullptr, W, H, nullptr, nullptr, 0, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        EXPECT_TRUE(rc == 0, "ml_odd_dim");
        CHECK_CUDA(cudaMemcpy(h.data(), dp, n * 8, cudaMemcpyDeviceToHost));
        bool fin = true;
        for (size_t i = 0; i < n * 4; ++i) if (!std::isfinite(h2f(h[i]))) fin = false;
        EXPECT_TRUE(fin, "ml_odd_dim_finite");
        CHECK_CUDA(cudaFree(dp));
    }
}

/* ---- 3. Exact CPU FP64 Parity for Color Guided Filter ---- */
static void cpu_box_filter_f64(const std::vector<double>& src, std::vector<double>& dst, int W, int H, int r) {
    dst.assign(static_cast<size_t>(W) * H, 0.0);
    for (int y = 0; y < H; ++y) {
        int y0 = std::max(0, y - r), y1 = std::min(H - 1, y + r);
        for (int x = 0; x < W; ++x) {
            int x0 = std::max(0, x - r), x1 = std::min(W - 1, x + r);
            double s = 0.0;
            int cnt = 0;
            for (int yy = y0; yy <= y1; ++yy) {
                for (int xx = x0; xx <= x1; ++xx) {
                    s += src[static_cast<size_t>(yy) * W + xx];
                    ++cnt;
                }
            }
            dst[static_cast<size_t>(y) * W + x] = s / cnt;
        }
    }
}

static void test_guided_filter() {
    std::printf("=== 3. He 2013 Color Guided Filter Exact FP64 Parity & Strand Snap ===\n");
    const int W = 48, H = 36, r = 5;
    const float eps = 1e-3f;
    const size_t n = static_cast<size_t>(W) * H;
    uint32_t seed = 0x13572468u;

    for (int ch : {3, 4}) {
        for (int srgb : {0, 1}) {
            std::vector<uint16_t> h_g(n * ch);
            std::vector<float> h_p(n);
            std::vector<double> Ir(n), Ig(n), Ib(n), P(n);
            for (size_t i = 0; i < n; ++i) {
                float cr = rand01(seed), cg = rand01(seed), cb = rand01(seed);
                h_g[i * ch + 0] = f2h(cr);
                h_g[i * ch + 1] = f2h(cg);
                h_g[i * ch + 2] = f2h(cb);
                if (ch == 4) h_g[i * ch + 3] = f2h(rand01(seed));
                float qr = h2f(h_g[i * ch + 0]);
                float qg = h2f(h_g[i * ch + 1]);
                float qb = h2f(h_g[i * ch + 2]);
                Ir[i] = srgb ? srgb_to_lin_cpu(qr) : qr;
                Ig[i] = srgb ? srgb_to_lin_cpu(qg) : qg;
                Ib[i] = srgb ? srgb_to_lin_cpu(qb) : qb;
                h_p[i] = rand01(seed);
                P[i] = h_p[i];
            }
            std::vector<double> mIr, mIg, mIb, mP;
            cpu_box_filter_f64(Ir, mIr, W, H, r);
            cpu_box_filter_f64(Ig, mIg, W, H, r);
            cpu_box_filter_f64(Ib, mIb, W, H, r);
            cpu_box_filter_f64(P,  mP,  W, H, r);
            std::vector<double> tmp(n), mrr, mrg, mrb, mgg, mgb, mbb, mrp, mgp, mbp;
            auto mul_box = [&](const auto& a, const auto& b, auto& out) {
                for (size_t i = 0; i < n; ++i) tmp[i] = a[i] * b[i];
                cpu_box_filter_f64(tmp, out, W, H, r);
            };
            mul_box(Ir, Ir, mrr); mul_box(Ir, Ig, mrg); mul_box(Ir, Ib, mrb);
            mul_box(Ig, Ig, mgg); mul_box(Ig, Ib, mgb); mul_box(Ib, Ib, mbb);
            mul_box(Ir, P,  mrp); mul_box(Ig, P,  mgp); mul_box(Ib, P,  mbp);

            std::vector<double> ar(n), ag(n), ab(n), bb(n);
            for (size_t i = 0; i < n; ++i) {
                double s00 = mrr[i] - mIr[i] * mIr[i] + eps;
                double s01 = mrg[i] - mIr[i] * mIg[i];
                double s02 = mrb[i] - mIr[i] * mIb[i];
                double s11 = mgg[i] - mIg[i] * mIg[i] + eps;
                double s12 = mgb[i] - mIg[i] * mIb[i];
                double s22 = mbb[i] - mIb[i] * mIb[i] + eps;
                double c0 = mrp[i] - mIr[i] * mP[i];
                double c1 = mgp[i] - mIg[i] * mP[i];
                double c2 = mbp[i] - mIb[i] * mP[i];
                double cf00 = s11 * s22 - s12 * s12;
                double cf01 = s02 * s12 - s01 * s22;
                double cf02 = s01 * s12 - s02 * s11;
                double cf11 = s00 * s22 - s02 * s02;
                double cf12 = s01 * s02 - s00 * s12;
                double cf22 = s00 * s11 - s01 * s01;
                double det = s00 * cf00 + s01 * cf01 + s02 * cf02;
                ar[i] = (cf00 * c0 + cf01 * c1 + cf02 * c2) / det;
                ag[i] = (cf01 * c0 + cf11 * c1 + cf12 * c2) / det;
                ab[i] = (cf02 * c0 + cf12 * c1 + cf22 * c2) / det;
                bb[i] = mP[i] - (ar[i] * mIr[i] + ag[i] * mIg[i] + ab[i] * mIb[i]);
            }
            std::vector<double> mar, mag, mab, mbb_o;
            cpu_box_filter_f64(ar, mar, W, H, r);
            cpu_box_filter_f64(ag, mag, W, H, r);
            cpu_box_filter_f64(ab, mab, W, H, r);
            cpu_box_filter_f64(bb, mbb_o, W, H, r);

            uint16_t* d_g = nullptr;
            float *d_p = nullptr, *d_o = nullptr, *d_inp = nullptr;
            void* d_ws = nullptr;
            size_t ws_b = fdit_alpha_guided_refine_ws_bytes(W, H);
            CHECK_CUDA(cudaMalloc(&d_g, n * ch * 2));
            CHECK_CUDA(cudaMalloc(&d_p, n * 4));
            CHECK_CUDA(cudaMalloc(&d_o, n * 4));
            CHECK_CUDA(cudaMalloc(&d_inp, n * 4));
            CHECK_CUDA(cudaMalloc(&d_ws, ws_b));
            CHECK_CUDA(cudaMemcpy(d_g, h_g.data(), n * ch * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_p, h_p.data(), n * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_inp, h_p.data(), n * 4, cudaMemcpyHostToDevice));

            EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_g, d_p, d_o, W, H, ch, r, eps, srgb, d_ws, ws_b, nullptr) == 0, "gf_oop_rc");
            EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_g, d_inp, d_inp, W, H, ch, r, eps, srgb, d_ws, ws_b, nullptr) == 0, "gf_inp_rc");
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> h_o(n), h_inp(n);
            CHECK_CUDA(cudaMemcpy(h_o.data(), d_o, n * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_inp.data(), d_inp, n * 4, cudaMemcpyDeviceToHost));
            EXPECT_TRUE(std::memcmp(h_o.data(), h_inp.data(), n * 4) == 0, "gf_inplace_eq_oop");

            double max_abs = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double ref = std::max(0.0, std::min(1.0, mar[i] * Ir[i] + mag[i] * Ig[i] + mab[i] * Ib[i] + mbb_o[i]));
                max_abs = std::max(max_abs, std::abs(h_o[i] - ref));
            }
            std::printf("  gf ch=%d srgb=%d max_abs_vs_fp64=%.3e\n", ch, srgb, max_abs);
            EXPECT_TRUE(max_abs < 5e-5, "gf_fp64_parity");

            CHECK_CUDA(cudaFree(d_g));
            CHECK_CUDA(cudaFree(d_p));
            CHECK_CUDA(cudaFree(d_o));
            CHECK_CUDA(cudaFree(d_inp));
            CHECK_CUDA(cudaFree(d_ws));
        }
    }

    /* Fine edge + flyaway strand snapping (coarse dilated mask over sharp dark foreground + strand) */
    const int SW = 64, SH = 64;
    const size_t sn = static_cast<size_t>(SW) * SH;
    std::vector<uint16_t> sg(sn * 3);
    std::vector<float> sa_gt(sn, 0.0f), sa_blur(sn, 0.0f);
    for (int y = 0; y < SH; ++y) {
        for (int x = 0; x < SW; ++x) {
            float a = (x < 28) ? 1.0f : 0.0f;
            if ((x == 31 || x == 32) && y >= 8 && y < 56) a = 0.85f; /* flyaway lock next to hairline */
            sa_gt[y * SW + x] = a;
            float col_r = a * 0.12f + (1.0f - a) * 0.96f;
            float col_g = a * 0.08f + (1.0f - a) * 0.97f;
            float col_b = a * 0.06f + (1.0f - a) * 1.00f;
            sg[(y * SW + x) * 3 + 0] = f2h(col_r);
            sg[(y * SW + x) * 3 + 1] = f2h(col_g);
            sg[(y * SW + x) * 3 + 2] = f2h(col_b);
        }
    }
    for (int y = 0; y < SH; ++y) {
        for (int x = 0; x < SW; ++x) {
            /* Coarse aliased/blurred segmentation mask (misses gap between hairline & strand) */
            float m = (x < 34 && y >= 8 && y < 56) ? 1.0f : ((x < 28) ? 1.0f : 0.0f);
            sa_blur[y * SW + x] = m;
        }
    }
    std::vector<float> sa_coarse(sn, 0.0f);
    for (int y = 0; y < SH; ++y) {
        for (int x = 0; x < SW; ++x) {
            float s = 0.0f; int c = 0;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    int yy = std::max(0, std::min(SH - 1, y + dy));
                    int xx = std::max(0, std::min(SW - 1, x + dx));
                    s += sa_blur[yy * SW + xx]; ++c;
                }
            sa_coarse[y * SW + x] = s / c;
        }
    }
    sa_blur.swap(sa_coarse);
    uint16_t* d_sg = nullptr; float *d_sb = nullptr, *d_so = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sg, sn * 6));
    CHECK_CUDA(cudaMalloc(&d_sb, sn * 4));
    CHECK_CUDA(cudaMalloc(&d_so, sn * 4));
    CHECK_CUDA(cudaMemcpy(d_sg, sg.data(), sn * 6, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sb, sa_blur.data(), sn * 4, cudaMemcpyHostToDevice));
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_sg, d_sb, d_so, SW, SH, 3, 8, 1e-4f, 0, nullptr, 0, nullptr) == 0, "gf_strand_rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> sa_out(sn);
    CHECK_CUDA(cudaMemcpy(sa_out.data(), d_so, sn * 4, cudaMemcpyDeviceToHost));
    double mae_in = 0.0, mae_out = 0.0;
    for (size_t i = 0; i < sn; ++i) {
        mae_in += std::abs(sa_blur[i] - sa_gt[i]);
        mae_out += std::abs(sa_out[i] - sa_gt[i]);
    }
    mae_in /= sn; mae_out /= sn;
    std::printf("  strand snap: coarse_mae=%.4f -> refined_mae=%.4f (gap x=29: %.3f->%.3f, strand x=31: %.3f->%.3f, gt=0.850)\n",
                mae_in, mae_out, sa_blur[32 * SW + 29], sa_out[32 * SW + 29], sa_blur[32 * SW + 31], sa_out[32 * SW + 31]);
    /* Flat dilated coarse mask has 0.000 contrast between bright gap (x=29) & dark strand (x=31);
     * exact He 2013 Guided Filter recovers >0.25 contrast in 1 pass & snaps right onto the strand! */
    EXPECT_TRUE(sa_out[32 * SW + 29] < 0.70f && sa_out[32 * SW + 31] > 0.75f &&
                (sa_out[32 * SW + 31] - sa_out[32 * SW + 29]) > 0.25f, "gf_strand_snap");

    /* Pure blurred step-edge recovery check: blurred mask snaps back onto sharp RGB edge (>4x MAE drop) */
    for (int y = 0; y < SH; ++y) {
        for (int x = 0; x < SW; ++x) {
            float a = (x < 32) ? 1.0f : 0.0f;
            sa_gt[y * SW + x] = a;
            sg[(y * SW + x) * 3 + 0] = f2h(a * 0.12f + (1.0f - a) * 0.96f);
            sg[(y * SW + x) * 3 + 1] = f2h(a * 0.08f + (1.0f - a) * 0.97f);
            sg[(y * SW + x) * 3 + 2] = f2h(a * 0.06f + (1.0f - a) * 1.00f);
            sa_blur[y * SW + x] = std::max(0.0f, std::min(1.0f, (36.0f - static_cast<float>(x)) / 8.0f));
        }
    }
    CHECK_CUDA(cudaMemcpy(d_sg, sg.data(), sn * 6, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sb, sa_blur.data(), sn * 4, cudaMemcpyHostToDevice));
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_sg, d_sb, d_so, SW, SH, 3, 10, 1e-4f, 0, nullptr, 0, nullptr) == 0, "gf_edge_rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(sa_out.data(), d_so, sn * 4, cudaMemcpyDeviceToHost));
    double em_in = 0.0, em_out = 0.0;
    for (size_t i = 0; i < sn; ++i) {
        em_in += std::abs(sa_blur[i] - sa_gt[i]);
        em_out += std::abs(sa_out[i] - sa_gt[i]);
    }
    em_in /= sn; em_out /= sn;
    const float blur_jump = sa_blur[32 * SW + 31] - sa_blur[32 * SW + 32];
    const float ref_jump  = sa_out[32 * SW + 31]  - sa_out[32 * SW + 32];
    std::printf("  edge snap:   step jump x=31->32: blur=%.3f -> refined=%.3f (%.2fx sharper; mae=%.4f->%.4f)\n",
                blur_jump, ref_jump, ref_jump / std::max(blur_jump, 1e-6f), em_in, em_out);
    EXPECT_TRUE(ref_jump > blur_jump * 5.0f && ref_jump > 0.70f, "gf_edge_snap_sharp");

    /* Radius > max(W, H) tiny dim check */
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_sg, d_sb, d_so, 5, 3, 3, 16, 1e-3f, 0, nullptr, 0, nullptr) == 0, "gf_tiny_big_r");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_sg, d_sb, d_so, 1, 1, 3, 8, 1e-3f, 0, nullptr, 0, nullptr) == 0, "gf_1x1");
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaFree(d_sg)); CHECK_CUDA(cudaFree(d_sb)); CHECK_CUDA(cudaFree(d_so));
}

/* ---- 4. Upgraded fdit_alpha_defringe_f16 (compat + real composite) ---- */
static void test_defringe_compat_and_physics() {
    std::printf("=== 4. Upgraded fdit_alpha_defringe_f16 ===\n");
    const int W = 64, H = 64;
    const size_t n = static_cast<size_t>(W) * H;
    /* 4a: Non-physical zero-RGB overhang ring (test_edit_e1 contract) */
    std::vector<uint16_t> h_in(n * 4);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = static_cast<float>(x - 32), dy = static_cast<float>(y - 32);
            float r = std::sqrt(dx * dx + dy * dy);
            size_t i = static_cast<size_t>(y) * W + x;
            if (r <= 14.0f) {
                h_in[i*4+0] = f2h(0.90f); h_in[i*4+1] = f2h(0.15f); h_in[i*4+2] = f2h(0.10f); h_in[i*4+3] = f2h(1.0f);
            } else if (r <= 20.0f) {
                h_in[i*4+0] = f2h(0.0f);  h_in[i*4+1] = f2h(0.0f);  h_in[i*4+2] = f2h(0.0f);  h_in[i*4+3] = f2h(0.40f);
            } else {
                h_in[i*4+0] = f2h(0.0f);  h_in[i*4+1] = f2h(0.0f);  h_in[i*4+2] = f2h(0.0f);  h_in[i*4+3] = f2h(0.0f);
            }
        }
    }
    uint16_t *d_in = nullptr, *d_out = nullptr, *d_inp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, n * 8));
    CHECK_CUDA(cudaMalloc(&d_out, n * 8));
    CHECK_CUDA(cudaMalloc(&d_inp, n * 8));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_inp, h_in.data(), n * 8, cudaMemcpyHostToDevice));
    EXPECT_TRUE(fdit_alpha_defringe_f16(d_in, d_out, W, H, 0.95f, 8, nullptr) == 0, "df_ring_rc");
    EXPECT_TRUE(fdit_alpha_defringe_f16(d_inp, d_inp, W, H, 0.95f, 8, nullptr) == 0, "df_ring_inp_rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> h_out(n * 4), h_inp(n * 4);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, n * 8, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_inp.data(), d_inp, n * 8, cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::memcmp(h_out.data(), h_inp.data(), n * 8) == 0, "df_ring_inplace_0ulp");
    float hr = h2f(h_out[(32 * W + 48) * 4 + 0]); /* r = 16 */
    std::printf("  overhang ring r=16: red=%.4f (expect > 0.85)\n", hr);
    EXPECT_TRUE(hr > 0.85f, "df_ring_hr_gt_085");

    /* 4b: Real physical composite I = a*F + (1-a)*B */
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float a = std::max(0.0f, std::min(1.0f, (40.0f - static_cast<float>(x)) / 16.0f));
            size_t i = static_cast<size_t>(y) * W + x;
            h_in[i*4+0] = f2h(a * 0.90f + (1.0f - a) * 0.15f);
            h_in[i*4+1] = f2h(a * 0.15f + (1.0f - a) * 0.07f);
            h_in[i*4+2] = f2h(a * 0.10f + (1.0f - a) * 0.03f);
            h_in[i*4+3] = f2h(a);
        }
    }
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n * 8, cudaMemcpyHostToDevice));
    EXPECT_TRUE(fdit_alpha_defringe_f16(d_in, d_out, W, H, 0.99f, 4, nullptr) == 0, "df_phys_rc");
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, n * 8, cudaMemcpyDeviceToHost));
    float fr = h2f(h_out[(32 * W + 34) * 4 + 0]); /* a = 0.375 -> raw = 0.431, true = 0.90 */
    std::printf("  physical composite a=0.375: raw=0.431 -> defringed_r=%.4f (true=0.900)\n", fr);
    EXPECT_TRUE(std::abs(fr - 0.90f) < 0.01f, "df_phys_unmix");

    CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_out)); CHECK_CUDA(cudaFree(d_inp));
}

/* ---- 5. CUDA-Graph Capture & [0,0,0] B VRAM Leak ---- */
static void test_graph_and_leak(const char* alpha_ckpt) {
    std::printf("=== 5. CUDA-Graph Capture & [0, 0, 0] B VRAM Leak ===\n");
    const int W = 256, H = 192;
    const size_t n = static_cast<size_t>(W) * H;
    const size_t ml_ws = fdit_alpha_estimate_foreground_ml_ws_bytes(W, H);
    const size_t gf_ws = fdit_alpha_guided_refine_ws_bytes(W, H);

    uint16_t *d_in = nullptr, *d_out_e = nullptr, *d_out_g = nullptr;
    float *d_a = nullptr, *d_ao_e = nullptr, *d_ao_g = nullptr;
    void *d_mws = nullptr, *d_gws = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, n * 8));
    CHECK_CUDA(cudaMalloc(&d_out_e, n * 8));
    CHECK_CUDA(cudaMalloc(&d_out_g, n * 8));
    CHECK_CUDA(cudaMalloc(&d_a, n * 4));
    CHECK_CUDA(cudaMalloc(&d_ao_e, n * 4));
    CHECK_CUDA(cudaMalloc(&d_ao_g, n * 4));
    CHECK_CUDA(cudaMalloc(&d_mws, ml_ws));
    CHECK_CUDA(cudaMalloc(&d_gws, gf_ws));

    std::vector<uint16_t> h_in(n * 4);
    std::vector<float> h_a(n);
    uint32_t seed = 0xCAFEBABEu;
    for (size_t i = 0; i < n; ++i) {
        h_in[i*4+0] = f2h(rand01(seed));
        h_in[i*4+1] = f2h(rand01(seed));
        h_in[i*4+2] = f2h(rand01(seed));
        h_a[i] = rand01(seed);
        h_in[i*4+3] = f2h(h_a[i]);
    }
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), n * 4, cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* Eager reference */
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out_e, nullptr, W, H, nullptr, d_mws, ml_ws, st) == 0, "graph_eager_ml");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, d_a, d_ao_e, W, H, 4, 6, 1e-3f, 1, d_gws, gf_ws, st) == 0, "graph_eager_gf");
    CHECK_CUDA(cudaStreamSynchronize(st));

    /* Captured CUDA Graph */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    int rc1 = fdit_alpha_estimate_foreground_ml_f16(d_in, d_out_g, nullptr, W, H, nullptr, d_mws, ml_ws, st);
    int rc2 = fdit_alpha_guided_refine_f32(d_in, d_a, d_ao_g, W, H, 4, 6, 1e-3f, 1, d_gws, gf_ws, st);
    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
    EXPECT_TRUE(rc1 == 0 && rc2 == 0, "graph_capture_rc");
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int r = 0; r < 3; ++r) {
        CHECK_CUDA(cudaMemsetAsync(d_out_g, 0, n * 8, st));
        CHECK_CUDA(cudaMemsetAsync(d_ao_g, 0, n * 4, st));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
    }
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<uint16_t> hoe(n * 4), hog(n * 4);
    std::vector<float> hae(n), hag(n);
    CHECK_CUDA(cudaMemcpy(hoe.data(), d_out_e, n * 8, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hog.data(), d_out_g, n * 8, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hae.data(), d_ao_e, n * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hag.data(), d_ao_g, n * 4, cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::memcmp(hoe.data(), hog.data(), n * 8) == 0, "graph_ml_0ulp");
    EXPECT_TRUE(std::memcmp(hae.data(), hag.data(), n * 4) == 0, "graph_gf_0ulp");
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));

    /* 3-cycle VRAM leak check: auto-alloc MLFE + Guided Filter */
    EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out_e, nullptr, W, H, nullptr, nullptr, 0, st) == 0, "leak_warm_ml");
    EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, d_a, d_ao_e, W, H, 4, 6, 1e-3f, 1, nullptr, 0, st) == 0, "leak_warm_gf");
    CHECK_CUDA(cudaStreamSynchronize(st));
    size_t f0 = 0, tot = 0;
    CHECK_CUDA(cudaMemGetInfo(&f0, &tot));
    int64_t deltas[3] = {0, 0, 0};
    for (int c = 0; c < 3; ++c) {
        size_t fb = 0, fa = 0;
        CHECK_CUDA(cudaMemGetInfo(&fb, &tot));
        EXPECT_TRUE(fdit_alpha_estimate_foreground_ml_f16(d_in, d_out_e, nullptr, W, H, nullptr, nullptr, 0, st) == 0, "leak_ml");
        EXPECT_TRUE(fdit_alpha_guided_refine_f32(d_in, d_a, d_ao_e, W, H, 4, 6, 1e-3f, 1, nullptr, 0, st) == 0, "leak_gf");
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemGetInfo(&fa, &tot));
        deltas[c] = static_cast<int64_t>(fb) - static_cast<int64_t>(fa);
    }
    std::printf("  MLFE+GF auto-alloc leak deltas: [%lld, %lld, %lld] B\n",
                (long long)deltas[0], (long long)deltas[1], (long long)deltas[2]);
    EXPECT_TRUE(deltas[0] == 0 && deltas[1] == 0 && deltas[2] == 0, "leak_ml_gf_zero");

    CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_out_e)); CHECK_CUDA(cudaFree(d_out_g));
    CHECK_CUDA(cudaFree(d_a)); CHECK_CUDA(cudaFree(d_ao_e)); CHECK_CUDA(cudaFree(d_ao_g));
    CHECK_CUDA(cudaFree(d_mws)); CHECK_CUDA(cudaFree(d_gws));

    /* AlphaAnything odd dim (5x7), custom attention_heads=16 (head_dim=16 generic kernel), and 3-cycle leak */
    if (alpha_ckpt && alpha_ckpt[0]) {
        auto make_taps = [](int bh, int bw, std::vector<std::vector<float>>& bufs) {
            FditAlphaVaeTaps t{};
            bufs.clear();
            auto add = [&](int c, int h, int w, float val) -> const float* {
                bufs.emplace_back(static_cast<size_t>(c) * h * w);
                auto& v = bufs.back();
                for (size_t i = 0; i < v.size(); ++i)
                    v[i] = val * std::sin(static_cast<float>((i * 17u + c) & 1023u) * 0.013f);
                return v.data();
            };
            t.rgb_conv_in = add(512, bh, bw, 0.7f);
            for (int j = 0; j < 2; ++j) t.rgb_mid[j] = add(512, bh, bw, 0.5f + 0.1f * j);
            for (int j = 0; j < 3; ++j) t.rgb_up0[j] = add(512, bh, bw, 0.5f);
            for (int j = 0; j < 3; ++j) t.rgb_up1[j] = add(512, bh * 2, bw * 2, 0.4f);
            for (int j = 0; j < 3; ++j) t.rgb_up2[j] = add(256, bh * 4, bw * 4, 0.35f);
            for (int j = 0; j < 3; ++j) t.rgb_up3[j] = add(128, bh * 8, bw * 8, 0.3f);
            t.taps_are_device = 0;
            return t;
        };

        /* Odd base 5x7 + head_dim=16 (16 heads -> tests hardened generic cross-attn) */
        {
            fdit_alpha_decoder_t* dec = nullptr;
            EXPECT_TRUE(fdit_alpha_decoder_create(alpha_ckpt, -1.0f, 16, &dec) == 0, "aa_create_h16");
            std::vector<std::vector<float>> bufs;
            bufs.reserve(16);
            FditAlphaVaeTaps t = make_taps(5, 7, bufs);
            std::vector<float> oa(40 * 56), os(40 * 56);
            EXPECT_TRUE(fdit_alpha_decoder_run_from_taps_f32(dec, &t, 5, 7, oa.data(), os.data(), 0, st) == 0, "aa_run_5x7_h16");
            bool ok = true;
            for (size_t i = 0; i < oa.size(); ++i)
                if (!std::isfinite(oa[i]) || oa[i] < 0.0f || oa[i] > 1.0f || !std::isfinite(os[i])) ok = false;
            EXPECT_TRUE(ok, "aa_5x7_h16_finite");
            fdit_alpha_decoder_destroy(dec);
            std::printf("  AlphaAnything odd 5x7 (M=35) + attention_heads=16 (head_dim=16): PASS\n");
        }

        /* 3-cycle create/run/destroy + steady-state reuse leak check */
        std::vector<std::vector<float>> bufs;
        bufs.reserve(16);
        FditAlphaVaeTaps t = make_taps(16, 16, bufs);
        std::vector<float> oa(128 * 128);
        /* Warmup cuBLASLt context once */
        {
            fdit_alpha_decoder_t* dw = nullptr;
            EXPECT_TRUE(fdit_alpha_decoder_create(alpha_ckpt, -1.0f, 8, &dw) == 0, "aa_warm_c");
            EXPECT_TRUE(fdit_alpha_decoder_run_from_taps_f32(dw, &t, 16, 16, oa.data(), nullptr, 0, st) == 0, "aa_warm_r");
            fdit_alpha_decoder_destroy(dw);
        }
        int64_t ad_d[3] = {0, 0, 0};
        for (int c = 0; c < 3; ++c) {
            size_t fb = 0, fa = 0;
            CHECK_CUDA(cudaMemGetInfo(&fb, &tot));
            fdit_alpha_decoder_t* d = nullptr;
            EXPECT_TRUE(fdit_alpha_decoder_create(alpha_ckpt, -1.0f, 8, &d) == 0, "aa_leak_c");
            EXPECT_TRUE(fdit_alpha_decoder_run_from_taps_f32(d, &t, 16, 16, oa.data(), nullptr, 0, st) == 0, "aa_leak_r");
            fdit_alpha_decoder_destroy(d);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemGetInfo(&fa, &tot));
            ad_d[c] = static_cast<int64_t>(fb) - static_cast<int64_t>(fa);
        }
        std::printf("  AlphaAnything create/run/destroy leak deltas: [%lld, %lld, %lld] B\n",
                    (long long)ad_d[0], (long long)ad_d[1], (long long)ad_d[2]);
        EXPECT_TRUE(ad_d[0] == 0 && ad_d[1] == 0 && ad_d[2] == 0, "aa_leak_zero");

        /* Steady-state reuse across 3 calls */
        fdit_alpha_decoder_t* dr = nullptr;
        EXPECT_TRUE(fdit_alpha_decoder_create(alpha_ckpt, -1.0f, 8, &dr) == 0, "aa_reuse_c");
        FditAlphaDecoderInfo info{};
        fdit_alpha_decoder_get_info(dr, &info);
        std::printf("  AlphaAnything FP16 NHWC weights_vram: %.2f MiB (load=%.1f ms, tensors=%d)\n",
                    static_cast<double>(info.weights_vram_bytes) / (1024.0 * 1024.0),
                    info.load_ms, info.num_tensors_loaded);
        EXPECT_TRUE(info.weights_vram_bytes < 28u * 1024u * 1024u, "aa_weights_fp16_compact");
        EXPECT_TRUE(fdit_alpha_decoder_run_from_taps_f32(dr, &t, 16, 16, oa.data(), nullptr, 0, st) == 0, "aa_reuse_warm");
        int64_t rd[3] = {0, 0, 0};
        for (int c = 0; c < 3; ++c) {
            size_t fb = 0, fa = 0;
            CHECK_CUDA(cudaMemGetInfo(&fb, &tot));
            EXPECT_TRUE(fdit_alpha_decoder_run_from_taps_f32(dr, &t, 16, 16, oa.data(), nullptr, 0, st) == 0, "aa_reuse_r");
            CHECK_CUDA(cudaMemGetInfo(&fa, &tot));
            rd[c] = static_cast<int64_t>(fb) - static_cast<int64_t>(fa);
        }
        std::printf("  AlphaAnything steady-state reuse leak deltas: [%lld, %lld, %lld] B\n",
                    (long long)rd[0], (long long)rd[1], (long long)rd[2]);
        EXPECT_TRUE(rd[0] == 0 && rd[1] == 0 && rd[2] == 0, "aa_reuse_leak_zero");
        fdit_alpha_decoder_destroy(dr);
    }
    CHECK_CUDA(cudaStreamDestroy(st));
}

/* ---- 6. Latency Benchmarks ---- */
static void run_benchmarks(const char* alpha_ckpt) {
    std::printf("=== 6. GPU Latency Benchmarks (warmup=3, median of 15) ===\n");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));

    const int res[][2] = {{1024, 1024}, {2048, 2048}, {3840, 2160}};
    for (auto& r : res) {
        int W = r[0], H = r[1];
        size_t n = static_cast<size_t>(W) * H;
        size_t mws = fdit_alpha_estimate_foreground_ml_ws_bytes(W, H);
        size_t gws = fdit_alpha_guided_refine_ws_bytes(W, H);
        void *d_in = nullptr, *d_out = nullptr, *d_ws = nullptr;
        float *d_a = nullptr, *d_ao = nullptr;
        CHECK_CUDA(cudaMalloc(&d_in, n * 8));
        CHECK_CUDA(cudaMalloc(&d_out, n * 8));
        CHECK_CUDA(cudaMalloc(&d_a, n * 4));
        CHECK_CUDA(cudaMalloc(&d_ao, n * 4));
        CHECK_CUDA(cudaMalloc(&d_ws, std::max(mws, gws)));
        CHECK_CUDA(cudaMemset(d_in, 0x38, n * 8)); /* ~0.5 */
        CHECK_CUDA(cudaMemset(d_a, 0, n * 4));

        for (int i = 0; i < 3; ++i)
            fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, nullptr, d_ws, mws, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> tm(15);
        for (int i = 0; i < 15; ++i) {
            CHECK_CUDA(cudaEventRecord(e0));
            fdit_alpha_estimate_foreground_ml_f16(d_in, d_out, nullptr, W, H, nullptr, d_ws, mws, nullptr);
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            CHECK_CUDA(cudaEventElapsedTime(&tm[i], e0, e1));
        }

        for (int i = 0; i < 3; ++i)
            fdit_alpha_guided_refine_f32(d_in, d_a, d_ao, W, H, 4, 8, 1e-3f, 1, d_ws, gws, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> tg(15);
        for (int i = 0; i < 15; ++i) {
            CHECK_CUDA(cudaEventRecord(e0));
            fdit_alpha_guided_refine_f32(d_in, d_a, d_ao, W, H, 4, 8, 1e-3f, 1, d_ws, gws, nullptr);
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            CHECK_CUDA(cudaEventElapsedTime(&tg[i], e0, e1));
        }
        std::printf("  %dx%d: MLFE=%.3f ms (ws=%.1f MiB)  |  GuidedFilter(r=8)=%.3f ms (ws=%.1f MiB)\n",
                    W, H, median_ms(tm), mws / 1048576.0, median_ms(tg), gws / 1048576.0);
        CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_a)); CHECK_CUDA(cudaFree(d_ao));
        CHECK_CUDA(cudaFree(d_ws));
    }

    if (alpha_ckpt && alpha_ckpt[0]) {
        fdit_alpha_decoder_t* dec = nullptr;
        CHECK_CUDA(fdit_alpha_decoder_create(alpha_ckpt, -1.0f, 8, &dec) == 0 ? cudaSuccess : cudaErrorUnknown);
        for (int base : {64, 128}) {
            const int out_dim = base * 8;
            std::vector<float*> d_bufs;
            auto alloc_d = [&](int c, int h, int w) -> const float* {
                float* p = nullptr;
                size_t b = static_cast<size_t>(c) * h * w * 4;
                CHECK_CUDA(cudaMalloc(&p, b));
                CHECK_CUDA(cudaMemset(p, 0, b));
                d_bufs.push_back(p);
                return p;
            };
            FditAlphaVaeTaps td{};
            td.rgb_conv_in = alloc_d(512, base, base);
            for (int j = 0; j < 2; ++j) td.rgb_mid[j] = alloc_d(512, base, base);
            for (int j = 0; j < 3; ++j) td.rgb_up0[j] = alloc_d(512, base, base);
            for (int j = 0; j < 3; ++j) td.rgb_up1[j] = alloc_d(512, base * 2, base * 2);
            for (int j = 0; j < 3; ++j) td.rgb_up2[j] = alloc_d(256, base * 4, base * 4);
            for (int j = 0; j < 3; ++j) td.rgb_up3[j] = alloc_d(128, base * 8, base * 8);
            td.taps_are_device = 1;
            float* d_oa = nullptr;
            CHECK_CUDA(cudaMalloc(&d_oa, static_cast<size_t>(out_dim) * out_dim * 4));

            for (int i = 0; i < 3; ++i)
                fdit_alpha_decoder_run_from_taps_f32(dec, &td, base, base, d_oa, nullptr, 1, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> tdev(15);
            for (int i = 0; i < 15; ++i) {
                CHECK_CUDA(cudaEventRecord(e0));
                fdit_alpha_decoder_run_from_taps_f32(dec, &td, base, base, d_oa, nullptr, 1, nullptr);
                CHECK_CUDA(cudaEventRecord(e1));
                CHECK_CUDA(cudaEventSynchronize(e1));
                CHECK_CUDA(cudaEventElapsedTime(&tdev[i], e0, e1));
            }
            std::printf("  AlphaAnything %dx%d (base=%d, device taps): %.3f ms\n",
                        out_dim, out_dim, base, median_ms(tdev));
            CHECK_CUDA(cudaFree(d_oa));
            for (float* p : d_bufs) CHECK_CUDA(cudaFree(p));
        }
        fdit_alpha_decoder_destroy(dec);
    }

    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
}

int main(int argc, char** argv) {
    const char* alpha_ckpt = (argc > 1) ? argv[1] : "";
    test_api_guards();
    test_mlfe_physics();
    test_guided_filter();
    test_defringe_compat_and_physics();
    test_graph_and_leak(alpha_ckpt);
    run_benchmarks(alpha_ckpt);
    std::printf("\nSUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
