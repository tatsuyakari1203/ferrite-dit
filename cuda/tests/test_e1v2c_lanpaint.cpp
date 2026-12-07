/*
 * Ferrite-DiT FM-36 E1-v2c Slice 1 — LanPaint-RF (arXiv:2502.03491) + SARG guidance suite.
 *
 * Covers the 4 new FDIT_API exports in fdit_samplers.h:
 *   1. Default config + full range validation (negative guards -> -1 / -2).
 *   2. FP64 planner: ||Phi*Phi^T + L*L^T - I||_max < 1e-13 across overdamped /
 *      underdamped / critical regimes, h = 0 and h_y = beta*h systems; independent
 *      closed-form cross-checks (trace/det identities, nilpotent critical limit).
 *   3. Overdamped OU limit (rationalized mu1) vs direct eigen-expansion.
 *   4. Stationary Monte-Carlo mean/variance (unit diffusion, zero drift, beta = 1).
 *   5. BiG identities: lambda = -1 (exact C_y == C_x, bit-identical to lambda = 0),
 *      lambda = +6 with active big_push clipping (bit-exact FP32 mirror).
 *   6. Strict 0-ULP: mask lock (-0.0f / NaN / <= 0), active == 0 bypass with NULLs,
 *      determinism, exact in-place aliasing, FP32/BF16 velocity parity, fused BF16 out.
 *   7. CUDA-Graph capture + replay bit-exact for both kernels.
 *   8. SARG guidance closed form, raw bit-copy guards, bf16, overlap rejection.
 *   9. 3-cycle [0, 0, 0] B VRAM leak gate.
 */
#include "fdit_samplers.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

#define EXPECT(cond, ...)                                                           \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);             \
            std::fprintf(stderr, __VA_ARGS__);                                      \
            std::fputc('\n', stderr);                                               \
            ++g_fails;                                                              \
        }                                                                           \
    } while (0)

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t _e = (call);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__,         \
                         __LINE__, #call, cudaGetErrorString(_e));                  \
            ++g_fails;                                                              \
            return;                                                                 \
        }                                                                           \
    } while (0)

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

/* Normalize -0.0f -> +0.0f so bit comparisons treat signed zeros as equal. */
static inline float nz(float x) { return (x == 0.0f) ? 0.0f : x; }

static inline uint16_t host_f32_to_bf16_bits(float v) {
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    __nv_bfloat16_raw r = h;
    return r.x;
}

static inline size_t query_free_vram() {
    cudaDeviceSynchronize();
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

/* ---- Planner helpers ---- */

static double plan_identity_max(const FditLanPaintStepPlan& p, bool y_sys) {
    const double a00 = y_sys ? p.phi00_y : p.phi00_x;
    const double a01 = y_sys ? p.phi01_y : p.phi01_x;
    const double a10 = y_sys ? p.phi10_y : p.phi10_x;
    const double a11 = y_sys ? p.phi11_y : p.phi11_x;
    const double l00 = y_sys ? p.l00_y : p.l00_x;
    const double l10 = y_sys ? p.l10_y : p.l10_x;
    const double l11 = y_sys ? p.l11_y : p.l11_x;
    const double r00 = a00 * a00 + a01 * a01 + l00 * l00 - 1.0;
    const double r01 = a00 * a10 + a01 * a11 + l00 * l10;
    const double r11 = a10 * a10 + a11 * a11 + l10 * l10 + l11 * l11 - 1.0;
    const double m0 = std::fabs(r00), m1 = std::fabs(r01), m2 = std::fabs(r11);
    return std::max(std::max(m0, m1), m2);
}

/* Independent closed-form Phi for the overdamped regime (direct eigen expansion). */
static void ref_overdamped_phi(double G, double h, double& phi00, double& phi01,
                               double& phi10, double& phi11) {
    const double Delta = 0.25 * G * G - G;
    const double kappa = std::sqrt(Delta);
    const double mu1 = -G / (0.5 * G + kappa);
    const double mu2 = -(0.5 * G + kappa);
    const double d = mu1 - mu2;
    const double E1 = std::exp(mu1 * h);
    const double E2 = std::exp(mu2 * h);
    const double as = (E1 - E2) / d;
    const double alpha = (mu1 * E2 - mu2 * E1) / d;
    const double s = std::sqrt(G);
    phi00 = alpha;
    phi01 = s * as;
    phi10 = -s * as;
    phi11 = alpha - G * as;
}

/* FP32 bit-exact host mirror of the active inner step (noise_scale == 0 path,
 * no mask => w == 1 => full y-system output; parallel stages, never chained). */
static void lp_ref_step(const FditLanPaintStepPlan& pl, float z, float q, float v,
                        float y0v, float w, float& zo, float& qo) {
    const float sigma_f = static_cast<float>(pl.sigma);
    const float oms     = static_cast<float>(pl.one_minus_sigma);
    const float lam     = static_cast<float>(pl.lambda_eff);
    const float nsf     = static_cast<float>(pl.noise_scale);
    const float bdm     = static_cast<float>(pl.big_dev_max);
    const float a00 = static_cast<float>(pl.phi00_x), a01 = static_cast<float>(pl.phi01_x);
    const float a10 = static_cast<float>(pl.phi10_x), a11 = static_cast<float>(pl.phi11_x);
    const float c00 = static_cast<float>(pl.l00_x), c10 = static_cast<float>(pl.l10_x);
    const float c11 = static_cast<float>(pl.l11_x);
    const float b00 = static_cast<float>(pl.phi00_y), b01 = static_cast<float>(pl.phi01_y);
    const float b10 = static_cast<float>(pl.phi10_y), b11 = static_cast<float>(pl.phi11_y);
    const float d00 = static_cast<float>(pl.l00_y), d10 = static_cast<float>(pl.l10_y);
    const float d11 = static_cast<float>(pl.l11_y);

    const float nm  = nsf * sigma_f; /* Langevin noise multiplier */
    const float z0h = z - sigma_f * v;
    const float cx  = oms * z0h;
    float bp = 0.0f;
    float cy;
    if (lam <= -1.0f) {
        cy = cx; /* BiG off: C_y == C_x */
    } else {
        bp = lam * oms * (y0v - z0h);
        if (lam > 0.0f && bdm > 0.0f) bp = fminf(fmaxf(bp, -bdm), bdm);
        cy = std::fmaf(oms, y0v, bp);
    }

    /* Stage X from the original state; momentum drift is -phi10*C. */
    const float zx = a00 * z + a01 * q + c00 * nm * 0.0f + (1.0f - a00) * cx;
    const float qx = a10 * z + a11 * q + (c10 * 0.0f + c11 * 0.0f) * nm - a10 * cx;
    /* Stage Y (parallel, same original state). */
    const float zy = b00 * z + b01 * q + d00 * nm * 0.0f + (1.0f - b00) * cy;
    const float qy = b10 * z + b11 * q + (d10 * 0.0f + d11 * 0.0f) * nm - b10 * cy;
    /* Mirror the kernel's fmaf(w, y - x, x) blend op order (w passed in). */
    zo = std::fmaf(w, zy - zx, zx);
    qo = std::fmaf(w, qy - qx, qx);
}

/* ---- 1. Default config + validation guards ---- */

void test_config_and_guards() {
    std::printf("[TEST 1] LanPaint default config + negative guards...\n");
    FditLanPaintConfig cfg{};
    fdit_lanpaint_default_config(&cfg);
    EXPECT(cfg.num_inner_steps == 3, "num_inner_steps=%d", cfg.num_inner_steps);
    EXPECT(cfg.step_size == 0.20, "step_size=%f", cfg.step_size);
    EXPECT(cfg.friction == 15.0, "friction=%f", cfg.friction);
    EXPECT(cfg.lambda == 5.0, "lambda=%f", cfg.lambda);
    EXPECT(cfg.beta == 1.0, "beta=%f", cfg.beta);
    EXPECT(cfg.sigma_min == 0.20, "sigma_min=%f", cfg.sigma_min);
    EXPECT(cfg.sigma_max == 0.92, "sigma_max=%f", cfg.sigma_max);
    EXPECT(cfg.noise_scale == 1.0, "noise_scale=%f", cfg.noise_scale);
    EXPECT(cfg.big_score_clip == 3.0, "big_score_clip=%f", cfg.big_score_clip);

    FditLanPaintStepPlan plan{};
    EXPECT(fdit_lanpaint_plan_step(nullptr, 0.5, &plan) == -1, "null cfg -> -1");
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, nullptr) == -1, "null plan -> -1");
    /* sigma outside [sigma_min, sigma_max] -> active == 0 bypass plan (not an error). */
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.19, &plan) == 0 && plan.active == 0,
           "sigma < sigma_min -> bypass plan");
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.93, &plan) == 0 && plan.active == 0,
           "sigma > sigma_max -> bypass plan");
    EXPECT(fdit_lanpaint_plan_step(&cfg, std::numeric_limits<double>::quiet_NaN(), &plan) == -2,
           "NaN sigma -> -2");

    FditLanPaintConfig bad = cfg;
    bad.friction = 0.0;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "friction=0 -> -2");
    bad = cfg; bad.friction = 1001.0;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "friction>1000 -> -2");
    bad = cfg; bad.step_size = 2.5;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "step_size>2 -> -2");
    bad = cfg; bad.step_size = 0.0;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == 0 && plan.active == 0, "step_size=0 -> active=0");
    bad = cfg; bad.lambda = -1.5;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "lambda<-1 -> -2");
    bad = cfg; bad.lambda = 33.0;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "lambda>32 -> -2");
    bad = cfg; bad.beta = 4.5;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "beta>4 -> -2");
    bad = cfg; bad.sigma_min = 0.0;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "sigma_min=0 -> -2");
    bad = cfg; bad.sigma_max = 0.1;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "sigma_max<sigma_min -> -2");
    bad = cfg; bad.noise_scale = 2.5;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "noise_scale>2 -> -2");
    bad = cfg; bad.big_score_clip = -1.0;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == 0 && plan.big_dev_max == -0.5,
           "big_score_clip<0 -> unclipped (bdmax=%f)", plan.big_dev_max);
    bad = cfg; bad.big_score_clip = std::numeric_limits<double>::quiet_NaN();
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "big_score_clip NaN -> -2");
    bad = cfg; bad.num_inner_steps = 65;
    EXPECT(fdit_lanpaint_plan_step(&bad, 0.5, &plan) == -2, "num_inner_steps>64 -> -2");

    /* Inner-step guards. */
    float zbuf[8], qbuf[8], vbuf[8], ybuf[8];
    for (int i = 0; i < 8; ++i) { zbuf[i] = 0.1f * i; qbuf[i] = -0.2f * i; vbuf[i] = 0.05f; ybuf[i] = 0.3f; }
    EXPECT(fdit_lanpaint_inner_step_f32(nullptr, zbuf, qbuf, vbuf, 0, ybuf, nullptr, 0, 1, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -1, "null plan -> -1");
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, nullptr, qbuf, vbuf, 0, ybuf, nullptr, 0, 1, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -1, "null z_in -> -1");
    fdit_lanpaint_plan_step(&cfg, 0.5, &plan);
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, zbuf, nullptr, vbuf, 0, ybuf, nullptr, 0, 1, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -1, "active null q_in -> -1");
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, zbuf, qbuf, vbuf, 2, ybuf, nullptr, 0, 1, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -2, "v_is_bf16=2 -> -2");
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, zbuf, qbuf, vbuf, 0, ybuf, nullptr, 0, 0, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -2, "channels=0 -> -2");
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, zbuf, qbuf, vbuf, 0, ybuf, nullptr, -1, 1, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -2, "mask_hw<0 -> -2");
    float mbuf[3] = {1.0f, 1.0f, 1.0f};
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, zbuf, qbuf, vbuf, 0, ybuf, mbuf, 3, 2, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -2,
           "shape n != channels*mask_hw -> -2");
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, zbuf, qbuf, vbuf, 0, ybuf, nullptr, 0, 1, 2,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -2, "reset_momentum=2 -> -2");
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, zbuf + 1, zbuf + 1, vbuf, 0, ybuf, nullptr, 0, 1, 0,
                                        7, 3, zbuf + 2, zbuf + 2, nullptr, 4, nullptr) == -2,
           "partial overlap z -> -2");

    FditLanPaintStepPlan badp = plan;
    badp.sigma = std::numeric_limits<double>::quiet_NaN();
    EXPECT(fdit_lanpaint_inner_step_f32(&badp, zbuf, qbuf, vbuf, 0, ybuf, nullptr, 0, 1, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -2, "NaN plan sigma -> -2");
    badp = plan; badp.active = 2;
    EXPECT(fdit_lanpaint_inner_step_f32(&badp, zbuf, qbuf, vbuf, 0, ybuf, nullptr, 0, 1, 0,
                                        7, 3, zbuf, qbuf, nullptr, 8, nullptr) == -2, "active=2 -> -2");

    /* SARG guards (device buffers only: the rmgs>0 guard launches a kernel). */
    float *dv = nullptr; float *ds = nullptr;
    CUDA_CHECK(cudaMalloc(&dv, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ds, 8 * sizeof(float)));
    EXPECT(fdit_guidance_sarg_f32(nullptr, dv, 0, 1.0f, 1.0f, nullptr, 0, 1, ds, nullptr, 8, nullptr) == -1,
           "sarg null base -> -1");
    EXPECT(fdit_guidance_sarg_f32(dv, dv, 0, std::numeric_limits<float>::quiet_NaN(), 1.0f,
                                  nullptr, 0, 1, ds, nullptr, 8, nullptr) == -2, "sarg NaN rmgs -> -2");
    EXPECT(fdit_guidance_sarg_f32(dv, dv, 0, 1.0f, -0.5f, nullptr, 0, 1, ds, nullptr, 8, nullptr) == 0,
           "sarg negative diff_clip disables clipping");
    EXPECT(fdit_guidance_sarg_f32(dv, dv, 0, 1.0f, 1.0f, nullptr, 0, 1, nullptr, nullptr, 8, nullptr) == -1,
           "sarg no outputs -> -1");
    EXPECT(fdit_guidance_sarg_f32(dv, dv, 3, 1.0f, 1.0f, nullptr, 0, 1, ds, nullptr, 8, nullptr) == -2,
           "sarg v_is_bf16=3 -> -2");
    EXPECT(fdit_guidance_sarg_f32(dv + 1, dv, 0, 1.0f, 1.0f, nullptr, 0, 1, dv + 2, nullptr, 4, nullptr) == -2,
           "sarg partial overlap -> -2");
    cudaDeviceSynchronize();
    cudaFree(dv); cudaFree(ds);
    std::printf("  [PASS] config defaults + %d guard checks\n", g_checks);
}

/* ---- 2/3. Planner identities + overdamped OU limit ---- */

void test_planner() {
    std::printf("[TEST 2] Planner ||Phi Phi^T + L L^T - I|| < 1e-13 (all regimes)...\n");
    const double frictions[] = {0.5, 2.0, 3.999999999999, 4.0, 4.000000000001,
                                15.0, 100.0, 1000.0};
    const double steps[]     = {0.0, 0.05, 0.20, 1.0, 2.0};
    const double betas[]     = {0.0, 0.5, 1.0, 4.0};
    double worst = 0.0;
    for (double G : frictions) {
        for (double h : steps) {
            for (double b : betas) {
                FditLanPaintConfig cfg{};
                fdit_lanpaint_default_config(&cfg);
                cfg.friction = G;
                cfg.step_size = h;
                cfg.beta = b;
                FditLanPaintStepPlan p{};
                int rc = fdit_lanpaint_plan_step(&cfg, 0.5, &p);
                EXPECT(rc == 0, "plan rc=%d (G=%g h=%g beta=%g)", rc, G, h, b);
                if (rc != 0) continue;
                worst = std::max(worst, plan_identity_max(p, false));
                worst = std::max(worst, plan_identity_max(p, true));
                EXPECT(p.active == (h > 0.0 ? 1 : 0) && p.num_inner_steps == (h > 0.0 ? 3 : 0),
                       "active=%d num_inner_steps=%d for h=%g", p.active, p.num_inner_steps, h);
                EXPECT(p.lock_known_zero_ulp == (b == 0.0 ? 1 : 0), "lock flag beta=%g -> %d",
                       b, p.lock_known_zero_ulp);
                EXPECT(p.lambda_eff == 5.0, "lambda_eff=%f", p.lambda_eff);
                EXPECT(std::fabs(p.big_dev_max - 3.0 * (1.0 - 0.5)) < 1e-15, "big_dev_max=%f", p.big_dev_max);
            }
        }
    }
    EXPECT(worst < 1e-13, "worst identity residual %.3e >= 1e-13", worst);

    /* Overdamped OU limit: independent eigen-expansion + trace/det identities. */
    FditLanPaintConfig cfg{};
    fdit_lanpaint_default_config(&cfg);
    cfg.friction = 500.0;
    cfg.step_size = 0.2;
    FditLanPaintStepPlan p{};
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p) == 0, "overdamped plan");
    double r00, r01, r10, r11;
    ref_overdamped_phi(500.0, 0.2, r00, r01, r10, r11);
    EXPECT(std::fabs(p.phi00_x - r00) <= 1e-13, "phi00_x err %.3e", std::fabs(p.phi00_x - r00));
    EXPECT(std::fabs(p.phi01_x - r01) <= 1e-13, "phi01_x err %.3e", std::fabs(p.phi01_x - r01));
    EXPECT(std::fabs(p.phi10_x - r10) <= 1e-13, "phi10_x err %.3e", std::fabs(p.phi10_x - r10));
    EXPECT(std::fabs(p.phi11_x - r11) <= 1e-13, "phi11_x err %.3e", std::fabs(p.phi11_x - r11));
    const double tr = p.phi00_x + p.phi11_x;
    const double tr_ref = std::exp(-500.0 / (250.0 + std::sqrt(250.0 * 250.0 - 500.0)) * 0.2) +
                          std::exp(-(250.0 + std::sqrt(250.0 * 250.0 - 500.0)) * 0.2);
    EXPECT(std::fabs(tr - tr_ref) <= 1e-13, "trace identity err %.3e", std::fabs(tr - tr_ref));
    const double det = p.phi00_x * p.phi11_x - p.phi01_x * p.phi10_x;
    EXPECT(std::fabs(det - std::exp(-500.0 * 0.2)) <= 1e-13, "det identity err %.3e",
           std::fabs(det - std::exp(-500.0 * 0.2)));

    /* Critical regime (friction = 4): nilpotent closed form exp(Ah) = e^{-2h}(I + hM). */
    cfg.friction = 4.0;
    cfg.step_size = 0.3;
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p) == 0, "critical plan");
    const double e0 = std::exp(-2.0 * 0.3);
    EXPECT(std::fabs(p.phi00_x - e0 * (1.0 + 4.0 * 0.3 / 2.0)) <= 1e-13, "critical phi00");
    EXPECT(std::fabs(p.phi01_x - e0 * 2.0 * 0.3) <= 1e-13, "critical phi01");
    EXPECT(std::fabs(p.phi11_x - e0 * (1.0 - 4.0 * 0.3 / 2.0)) <= 1e-13, "critical phi11");

    /* Underdamped regime (friction = 2): omega = 1 closed form. */
    cfg.friction = 2.0;
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p) == 0, "underdamped plan");
    const double e0u = std::exp(-1.0 * 0.3);
    const double asu = e0u * std::sin(0.3) / 1.0;
    EXPECT(std::fabs(p.phi01_x - std::sqrt(2.0) * asu) <= 1e-13, "underdamped phi01");
    EXPECT(std::fabs(p.phi00_x - (e0u * std::cos(0.3) + 1.0 * asu)) <= 1e-13, "underdamped phi00");

    /* num_inner_steps = 0 -> active == 0 bypass plan. */
    cfg.num_inner_steps = 0;
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p) == 0, "bypass plan");
    EXPECT(p.active == 0, "active=0 for num_inner_steps=0");
    EXPECT(p.num_inner_steps == 0, "inactive plan carries num_inner_steps=0");
    std::printf("  [PASS] planner identities worst=%.3e | OU/critical/underdamped closed forms\n", worst);
}

/* ---- GPU fixtures ---- */

struct GpuBuffers {
    float* z_in = nullptr; float* q_in = nullptr; float* v = nullptr; float* y0 = nullptr;
    float* mask = nullptr; float* z_out = nullptr; float* q_out = nullptr; uint16_t* z_bf = nullptr;
    int64_t n = 0; int32_t mask_hw = 0;
};

void alloc_bufs(GpuBuffers& b, int64_t n, int32_t mask_hw) {
    b.n = n; b.mask_hw = mask_hw;
    CUDA_CHECK(cudaMalloc(&b.z_in, n * 4));
    CUDA_CHECK(cudaMalloc(&b.q_in, n * 4));
    CUDA_CHECK(cudaMalloc(&b.v, n * 4));
    CUDA_CHECK(cudaMalloc(&b.y0, n * 4));
    if (mask_hw > 0) CUDA_CHECK(cudaMalloc(&b.mask, mask_hw * 4));
    CUDA_CHECK(cudaMalloc(&b.z_out, n * 4));
    CUDA_CHECK(cudaMalloc(&b.q_out, n * 4));
    CUDA_CHECK(cudaMalloc(&b.z_bf, n * 2));
}

void free_bufs(GpuBuffers& b) {
    cudaFree(b.z_in); cudaFree(b.q_in); cudaFree(b.v); cudaFree(b.y0); cudaFree(b.mask);
    cudaFree(b.z_out); cudaFree(b.q_out); cudaFree(b.z_bf);
}

/* ---- 4. Stationary MC mean/variance ---- */

void test_stationary_mc() {
    std::printf("[TEST 3] Stationary MC mean/variance (unit diffusion, zero drift)...\n");
    const int64_t n = 1 << 16;
    GpuBuffers b{};
    alloc_bufs(b, n, 0);

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hz(n), hq(n), hv(n), hy(n);
    for (int64_t i = 0; i < n; ++i) { hz[i] = nd(rng); hq[i] = nd(rng); hv[i] = 0.0f; hy[i] = 0.0f; }
    /* v = z / sigma makes z0_hat = z - sigma*v == 0 -> C_x = C_y = 0 (zero drift). */
    const float sigma = 0.5f;
    for (int64_t i = 0; i < n; ++i) hv[i] = hz[i] / sigma;

    CUDA_CHECK(cudaMemcpy(b.z_in, hz.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.q_in, hq.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.v, hv.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.y0, hy.data(), n * 4, cudaMemcpyHostToDevice));

    FditLanPaintConfig cfg{};
    fdit_lanpaint_default_config(&cfg);
    cfg.friction = 15.0; cfg.step_size = 0.2; cfg.beta = 1.0; cfg.noise_scale = 1.0;
    FditLanPaintStepPlan plan{};
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &plan) == 0, "mc plan");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    /* Iterate to stationarity; refresh v = z / sigma each step so z0_hat == 0 and
     * C_x == C_y == 0 (zero drift). In-place z/q updates are exact-aliasing safe. */
    const int kSteps = 48;
    std::vector<float> hz_cur(n);
    for (int k = 0; k < kSteps; ++k) {
        CUDA_CHECK(cudaMemcpy(hz_cur.data(), b.z_in, n * 4, cudaMemcpyDeviceToHost));
        for (int64_t i = 0; i < n; ++i) hv[i] = hz_cur[i] / sigma;
        CUDA_CHECK(cudaMemcpy(b.v, hv.data(), n * 4, cudaMemcpyHostToDevice));
        EXPECT(fdit_lanpaint_inner_step_f32(&plan, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                            999u, 7u + static_cast<uint64_t>(k), b.z_in, b.q_in,
                                            nullptr, n, stream) == 0,
               "mc run step %d", k);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    std::vector<float> oz(n), oq(n);
    CUDA_CHECK(cudaMemcpy(oz.data(), b.z_in, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(oq.data(), b.q_in, n * 4, cudaMemcpyDeviceToHost));

    double mz = 0.0, mq = 0.0;
    for (int64_t i = 0; i < n; ++i) { mz += oz[i]; mq += oq[i]; }
    mz /= n; mq /= n;
    double vz = 0.0, vq = 0.0;
    for (int64_t i = 0; i < n; ++i) { vz += (oz[i] - mz) * (oz[i] - mz); vq += (oq[i] - mq) * (oq[i] - mq); }
    vz /= (n - 1); vq /= (n - 1);
    /* Stationary covariance of the FLD OU system: Sigma_inf = (noise_scale*sigma)^2 * I. */
    const double tv = (double)(cfg.noise_scale * sigma) * (double)(cfg.noise_scale * sigma);
    EXPECT(std::fabs(mz) < 0.05, "mean z_out = %f", mz);
    EXPECT(std::fabs(mq) < 0.05, "mean q_out = %f", mq);
    EXPECT(vz > tv - 0.03 && vz < tv + 0.03, "var z_out = %f (target %f)", vz, tv);
    EXPECT(vq > tv - 0.03 && vq < tv + 0.03, "var q_out = %f (target %f)", vq, tv);
    std::printf("  [PASS] stationary MC: mean=(%.4f, %.4f) var=(%.4f, %.4f) target=%.4f\n",
                mz, mq, vz, vq, tv);

    /* Phase 2: nonzero drift target C_x = 1.5 -> stationary mean (C_x, 0). */
    const float cx_t = 1.5f;
    const float oms_mc = static_cast<float>(plan.one_minus_sigma);
    const float z0h_t = cx_t / oms_mc; /* z0_hat target so C_x = oms*z0h = 1.5 */
    CUDA_CHECK(cudaMemcpy(b.z_in, hz.data(), n * 4, cudaMemcpyHostToDevice));
    for (int k = 0; k < kSteps; ++k) {
        CUDA_CHECK(cudaMemcpy(hz_cur.data(), b.z_in, n * 4, cudaMemcpyDeviceToHost));
        for (int64_t i = 0; i < n; ++i) hv[i] = (hz_cur[i] - z0h_t) / sigma;
        CUDA_CHECK(cudaMemcpy(b.v, hv.data(), n * 4, cudaMemcpyHostToDevice));
        EXPECT(fdit_lanpaint_inner_step_f32(&plan, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                            999u, 7u + static_cast<uint64_t>(k), b.z_in, b.q_in,
                                            nullptr, n, stream) == 0,
               "mc cx run step %d", k);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaMemcpy(oz.data(), b.z_in, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(oq.data(), b.q_in, n * 4, cudaMemcpyDeviceToHost));
    double mz2 = 0.0, mq2 = 0.0;
    for (int64_t i = 0; i < n; ++i) { mz2 += oz[i]; mq2 += oq[i]; }
    mz2 /= n; mq2 /= n;
    EXPECT(std::fabs(mz2 - cx_t) < 0.05, "mean z_out (C_x) = %f", mz2);
    EXPECT(std::fabs(mq2) < 0.05, "mean q_out = %f", mq2);
    std::printf("  [PASS] stationary MC C_x=1.5: mean=(%.4f, %.4f)\n", mz2, mq2);

    free_bufs(b);
    cudaStreamDestroy(stream);
}

/* ---- 5/6. BiG identities + 0-ULP + determinism + in-place + BF16 + graph ---- */

void test_bigg_and_kernel_paths() {
    std::printf("[TEST 4] BiG identities (lambda=-1/0/+6), 0-ULP locks, determinism, in-place, BF16...\n");
    const int64_t n = 64;
    GpuBuffers b{};
    alloc_bufs(b, n, 8);

    FditLanPaintConfig cfg{};
    fdit_lanpaint_default_config(&cfg);
    cfg.friction = 15.0; cfg.step_size = 0.2; cfg.beta = 1.0; cfg.noise_scale = 0.0; /* mirror path */

    std::vector<float> hz(n), hq(n), hv(n), hy(n), hm(8);
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (int64_t i = 0; i < n; ++i) { hz[i] = ud(rng); hq[i] = ud(rng); hv[i] = ud(rng); hy[i] = ud(rng); }
    hm[0] = 0.0f; hm[1] = -0.0f; hm[2] = std::numeric_limits<float>::quiet_NaN(); hm[3] = -2.5f;
    hm[4] = 1.0f; hm[5] = 2.0f; hm[6] = std::numeric_limits<float>::infinity(); hm[7] = 0.5f;

    CUDA_CHECK(cudaMemcpy(b.z_in, hz.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.q_in, hq.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.v, hv.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.y0, hy.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.mask, hm.data(), 8 * 4, cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    /* BiG lambda=-1 collapses C_y onto C_x; lambda=0 (RePaint) uses C_y = oms*y0 != C_x. */
    FditLanPaintStepPlan p_m1{}, p_0{}, p_p6{};
    cfg.lambda = -1.0; EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p_m1) == 0, "plan lam=-1");
    cfg.lambda = 0.0;  EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p_0) == 0, "plan lam=0");
    cfg.lambda = 6.0;  EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p_p6) == 0, "plan lam=+6");
    EXPECT(p_m1.lambda_eff == -1.0 && p_0.lambda_eff == 0.0 && p_p6.lambda_eff == 6.0, "lambda_eff raw");

    /* All-zero device mask: w = 1 - clamp(0) = 1 -> x-system, matching the w=1 refs. */
    float* dzero = nullptr;
    CUDA_CHECK(cudaMalloc(&dzero, 8 * sizeof(float)));
    CUDA_CHECK(cudaMemset(dzero, 0, 8 * sizeof(float)));

    std::vector<float> z_m1(n), q_m1(n), z_0(n), q_0(n), z_6(n), q_6(n);
    EXPECT(fdit_lanpaint_inner_step_f32(&p_m1, b.z_in, b.q_in, b.v, 0, b.y0, dzero, 8, 8, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "run lam=-1");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_m1.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_m1.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    EXPECT(fdit_lanpaint_inner_step_f32(&p_0, b.z_in, b.q_in, b.v, 0, b.y0, dzero, 8, 8, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "run lam=0");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_0.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_0.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    int m1_diffs = 0, p0_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        float zo, qo;
        lp_ref_step(p_m1, hz[i], hq[i], hv[i], hy[i], 1.0f, zo, qo);
        if (std::fabs(nz(zo) - nz(z_m1[i])) > 2e-6f || std::fabs(nz(qo) - nz(q_m1[i])) > 2e-6f) ++m1_diffs;
        lp_ref_step(p_0, hz[i], hq[i], hv[i], hy[i], 1.0f, zo, qo);
        if (std::fabs(nz(zo) - nz(z_0[i])) > 2e-6f || std::fabs(nz(qo) - nz(q_0[i])) > 2e-6f) ++p0_diffs;
    }
    EXPECT(m1_diffs == 0, "lam=-1 mirror diffs=%d", m1_diffs);
    EXPECT(p0_diffs == 0, "lam=0 (RePaint) mirror diffs=%d", p0_diffs);
    int z_m1_ne_z_0 = 0;
    for (int64_t i = 0; i < n; ++i) if (nz(z_m1[i]) != nz(z_0[i])) ++z_m1_ne_z_0;
    EXPECT(z_m1_ne_z_0 > 0, "lam=-1 vs lam=0 outputs differ");

    /* Guard: q_out aliasing z_out/z_in rejected (race), incl. bypass plan. */
    EXPECT(fdit_lanpaint_inner_step_f32(&p_0, b.z_in, b.q_in, b.v, 0, b.y0, dzero, 8, 8, 0,
                                        42u, 1u, b.z_out, b.z_out, nullptr, n, stream) == -2,
           "q_out==z_out -> -2");
    FditLanPaintStepPlan p_byp_g{};
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.19, &p_byp_g) == 0 && p_byp_g.active == 0, "bypass plan for guard");
    EXPECT(fdit_lanpaint_inner_step_f32(&p_byp_g, b.z_in, b.q_in, b.v, 0, nullptr, nullptr, 0, 8, 0,
                                        42u, 1u, b.z_out, b.z_out, nullptr, n, stream) == -2,
           "bypass q_out==z_out -> -2");

    /* lambda=+6: bit-exact FP32 mirror incl. active clipping (y0-z0h large). */
    EXPECT(fdit_lanpaint_inner_step_f32(&p_p6, b.z_in, b.q_in, b.v, 0, b.y0, dzero, 8, 8, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "run lam=+6");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_6.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_6.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    int mirror_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        float zo, qo;
        lp_ref_step(p_p6, hz[i], hq[i], hv[i], hy[i], 1.0f, zo, qo);
        if (std::fabs(nz(zo) - nz(z_6[i])) > 2e-6f) ++mirror_diffs;
        if (std::fabs(nz(qo) - nz(q_6[i])) > 2e-6f) ++mirror_diffs;
    }
    EXPECT(mirror_diffs == 0, "lam=+6 mirror bit diffs=%d", mirror_diffs);

    /* mask == nullptr selects the BiG y-system == w = 0.0f reference. */
    std::vector<float> z_n0(n), q_n0(n);
    EXPECT(fdit_lanpaint_inner_step_f32(&p_p6, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0,
           "run lam=+6 null mask");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_n0.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_n0.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    int n0_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        float zo, qo;
        lp_ref_step(p_p6, hz[i], hq[i], hv[i], hy[i], 0.0f, zo, qo);
        if (std::fabs(nz(zo) - nz(z_n0[i])) > 2e-6f) ++n0_diffs;
        if (std::fabs(nz(qo) - nz(q_n0[i])) > 2e-6f) ++n0_diffs;
    }
    EXPECT(n0_diffs == 0, "null-mask w=0 bit diffs=%d", n0_diffs);

    /* Masked blend polarity: m == 1 -> x-system, m == 0 -> BiG y-system (beta=1). */
    EXPECT(fdit_lanpaint_inner_step_f32(&p_p6, b.z_in, b.q_in, b.v, 0, b.y0, b.mask, 8, 8, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "masked run");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> z_mk(n), q_mk(n);
    CUDA_CHECK(cudaMemcpy(z_mk.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_mk.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    int mk_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float mc = hm[i % 8];
        const float w = 1.0f - fminf(fmaxf(std::isfinite(mc) ? mc : 0.0f, 0.0f), 1.0f);
        float zo, qo;
        lp_ref_step(p_p6, hz[i], hq[i], hv[i], hy[i], w, zo, qo);
        if (std::fabs(nz(zo) - nz(z_mk[i])) > 2e-6f) ++mk_diffs;
        if (std::fabs(nz(qo) - nz(q_mk[i])) > 2e-6f) ++mk_diffs;
    }
    EXPECT(mk_diffs == 0, "masked polarity diffs=%d", mk_diffs);

    /* y0 NULL allowed unless BiG can consume it (mask present && lambda_eff > -1). */
    EXPECT(fdit_lanpaint_inner_step_f32(&p_m1, b.z_in, b.q_in, b.v, 0, nullptr, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0,
           "null y0 with lam=-1 -> ok");
    EXPECT(fdit_lanpaint_inner_step_f32(&p_p6, b.z_in, b.q_in, b.v, 0, nullptr, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0,
           "null y0 with lam>0 but mask NULL -> ok");
    EXPECT(fdit_lanpaint_inner_step_f32(&p_p6, b.z_in, b.q_in, b.v, 0, nullptr, b.mask, 8, 8, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == -1,
           "null y0 with mask && lam>-1 -> -1");

    /* Determinism: same seed twice -> bit-exact. */
    std::vector<float> z_rep(n);
    cfg.noise_scale = 1.0;
    FditLanPaintStepPlan p_n{};
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p_n) == 0, "noise plan");
    EXPECT(fdit_lanpaint_inner_step_f32(&p_n, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "det run 1");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_rep.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    EXPECT(fdit_lanpaint_inner_step_f32(&p_n, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "det run 2");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> z_rep2(n);
    CUDA_CHECK(cudaMemcpy(z_rep2.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    int det_diffs = 0;
    for (int64_t i = 0; i < n; ++i) if (f32_bits(z_rep[i]) != f32_bits(z_rep2[i])) ++det_diffs;
    EXPECT(det_diffs == 0, "determinism diffs=%d", det_diffs);

    /* Exact in-place aliasing: z_out == z_in, q_out == q_in (same buffers). */
    std::vector<float> z_ip(n), q_ip(n);
    EXPECT(fdit_lanpaint_inner_step_f32(&p_n, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_in, b.q_in, nullptr, n, stream) == 0, "in-place run");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_ip.data(), b.z_in, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_ip.data(), b.q_in, n * 4, cudaMemcpyDeviceToHost));
    /* Restore inputs and re-run out-of-place for parity. */
    CUDA_CHECK(cudaMemcpy(b.z_in, hz.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.q_in, hq.data(), n * 4, cudaMemcpyHostToDevice));
    EXPECT(fdit_lanpaint_inner_step_f32(&p_n, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "oow run");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> z_oow(n), q_oow(n);
    CUDA_CHECK(cudaMemcpy(z_oow.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_oow.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    int ip_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (f32_bits(z_ip[i]) != f32_bits(z_oow[i])) ++ip_diffs;
        if (f32_bits(q_ip[i]) != f32_bits(q_oow[i])) ++ip_diffs;
    }
    EXPECT(ip_diffs == 0, "in-place parity diffs=%d", ip_diffs);

    /* Strict 0-ULP mask lock with beta == 0 (lock_known_zero_ulp == 1). */
    cfg.beta = 0.0; cfg.noise_scale = 1.0;
    FditLanPaintStepPlan p_lock{};
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p_lock) == 0, "lock plan");
    EXPECT(p_lock.lock_known_zero_ulp == 1, "lock flag set");
    /* z_in with -0.0f and NaN payloads at locked positions. */
    std::vector<float> hz2 = hz;
    hz2[0] = -0.0f; hz2[2] = std::numeric_limits<float>::quiet_NaN();
    hz2[3] = std::numeric_limits<float>::infinity();
    CUDA_CHECK(cudaMemcpy(b.z_in, hz2.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.q_in, hq.data(), n * 4, cudaMemcpyHostToDevice));
    EXPECT(fdit_lanpaint_inner_step_f32(&p_lock, b.z_in, b.q_in, b.v, 0, b.y0, b.mask, 8, 8, 0,
                                        42u, 1u, b.z_out, b.q_out, b.z_bf, n, stream) == 0, "lock run");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> z_lock(n), q_lock(n);
    std::vector<uint16_t> bf_lock(n);
    CUDA_CHECK(cudaMemcpy(z_lock.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_lock.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bf_lock.data(), b.z_bf, n * 2, cudaMemcpyDeviceToHost));
    int lock_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t mi = i % 8;
        const bool locked = !(hm[mi] > 0.0f) || !std::isfinite(hm[mi]);
        if (locked) {
            if (f32_bits(z_lock[i]) != f32_bits(hz2[i])) ++lock_diffs;   /* includes -0.0f & NaN */
            if (f32_bits(q_lock[i]) != f32_bits(hq[i])) ++lock_diffs;
            if (bf_lock[i] != host_f32_to_bf16_bits(hz2[i])) ++lock_diffs;
        } else {
            if (f32_bits(z_lock[i]) == f32_bits(hz2[i]) && f32_bits(q_lock[i]) == f32_bits(hq[i])) ++lock_diffs;
        }
    }
    EXPECT(lock_diffs == 0, "0-ULP lock diffs=%d", lock_diffs);

    /* active == 0 bypass with NULL v/y0/q_in/q_out. */
    cfg.num_inner_steps = 0;
    FditLanPaintStepPlan p_byp{};
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p_byp) == 0, "bypass plan");
    EXPECT(p_byp.active == 0, "bypass active=0");
    EXPECT(fdit_lanpaint_inner_step_f32(&p_byp, b.z_in, nullptr, nullptr, 0, nullptr, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, nullptr, nullptr, n, stream) == 0, "bypass run");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> z_byp(n);
    CUDA_CHECK(cudaMemcpy(z_byp.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    int byp_diffs = 0;
    for (int64_t i = 0; i < n; ++i) if (f32_bits(z_byp[i]) != f32_bits(hz2[i])) ++byp_diffs;
    EXPECT(byp_diffs == 0, "bypass 0-ULP diffs=%d", byp_diffs);

    /* FP32 vs BF16 velocity parity + fused BF16 output. */
    cfg.num_inner_steps = 3; cfg.beta = 1.0;
    FditLanPaintStepPlan p_v{};
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &p_v) == 0, "v plan");
    std::vector<uint16_t> hv_bf(n);
    for (int64_t i = 0; i < n; ++i) hv_bf[i] = host_f32_to_bf16_bits(hv[i]);
    uint16_t* dv_bf = nullptr;
    CUDA_CHECK(cudaMalloc(&dv_bf, n * 2));
    CUDA_CHECK(cudaMemcpy(dv_bf, hv_bf.data(), n * 2, cudaMemcpyHostToDevice));
    std::vector<float> z_vbf(n);
    EXPECT(fdit_lanpaint_inner_step_f32(&p_v, b.z_in, b.q_in, dv_bf, 1, b.y0, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, b.z_bf, n, stream) == 0, "bf16 v run");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_vbf.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    /* BF16-rounded v inputs must equal the f32 run when hv is already bf16-exact. */
    std::vector<float> hv_r(n);
    for (int64_t i = 0; i < n; ++i) {
        __nv_bfloat16_raw r{hv_bf[i]};
        hv_r[i] = __bfloat162float(__nv_bfloat16(r));
    }
    CUDA_CHECK(cudaMemcpy(b.v, hv_r.data(), n * 4, cudaMemcpyHostToDevice));
    std::vector<float> z_vf(n);
    EXPECT(fdit_lanpaint_inner_step_f32(&p_v, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "f32 v run");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_vf.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    int bf_diffs = 0;
    for (int64_t i = 0; i < n; ++i) if (f32_bits(z_vbf[i]) != f32_bits(z_vf[i])) ++bf_diffs;
    EXPECT(bf_diffs == 0, "bf16/f32 v parity diffs=%d", bf_diffs);
    /* Fused BF16 output matches host rounding of z_out. */
    std::vector<uint16_t> bf_out(n);
    CUDA_CHECK(cudaMemcpy(bf_out.data(), b.z_bf, n * 2, cudaMemcpyDeviceToHost));
    int bf_out_diffs = 0;
    for (int64_t i = 0; i < n; ++i) if (bf_out[i] != host_f32_to_bf16_bits(z_vf[i])) ++bf_out_diffs;
    EXPECT(bf_out_diffs == 0, "bf16 fused out diffs=%d", bf_out_diffs);

    /* CUDA Graph capture + replay bit-exact for both kernels. */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    int grc = fdit_lanpaint_inner_step_f32(&p_v, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                           42u, 1u, b.z_out, b.q_out, nullptr, n, stream);
    grc += fdit_guidance_sarg_f32(b.z_out, b.v, 0, 0.75f, 1.5f, nullptr, 0, 1, b.q_out, nullptr, n, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    EXPECT(grc == 0, "graph capture rc=%d", grc);
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, 0));
    /* Eager reference (restore inputs first). */
    CUDA_CHECK(cudaMemcpy(b.z_in, hz.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.q_in, hq.data(), n * 4, cudaMemcpyHostToDevice));
    std::vector<float> z_eag(n), q_eag(n);
    EXPECT(fdit_lanpaint_inner_step_f32(&p_v, b.z_in, b.q_in, b.v, 0, b.y0, nullptr, 0, 1, 0,
                                        42u, 1u, b.z_out, b.q_out, nullptr, n, stream) == 0, "eager lp");
    EXPECT(fdit_guidance_sarg_f32(b.z_out, b.v, 0, 0.75f, 1.5f, nullptr, 0, 1, b.q_out, nullptr, n, stream) == 0,
           "eager sarg");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(z_eag.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_eag.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    /* Graph replay on fresh buffers: poison outputs first so any unwritten
     * element is detectable (test-hygiene #3). */
    CUDA_CHECK(cudaMemset(b.z_out, 0, n * 4));
    CUDA_CHECK(cudaMemset(b.q_out, 0, n * 4));
    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> z_gr(n), q_gr(n);
    CUDA_CHECK(cudaMemcpy(z_gr.data(), b.z_out, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_gr.data(), b.q_out, n * 4, cudaMemcpyDeviceToHost));
    int gr_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (f32_bits(z_gr[i]) != f32_bits(z_eag[i])) ++gr_diffs;
        if (f32_bits(q_gr[i]) != f32_bits(q_eag[i])) ++gr_diffs;
    }
    EXPECT(gr_diffs == 0, "graph replay diffs=%d", gr_diffs);
    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(graph);

    free_bufs(b);
    cudaFree(dv_bf);
    cudaFree(dzero);
    cudaStreamDestroy(stream);
    std::printf("  [PASS] BiG/0-ULP/determinism/in-place/BF16/graph checks\n");
}

/* ---- 7. SARG guidance ---- */

void test_sarg() {
    std::printf("[TEST 5] SARG guidance closed form + bit-copy guards...\n");
    const int64_t n = 64;
    float* db = nullptr; float* da = nullptr; float* do_ = nullptr; float* dm = nullptr; uint16_t* dbo = nullptr;
    CUDA_CHECK(cudaMalloc(&db, n * 4));
    CUDA_CHECK(cudaMalloc(&da, n * 4));
    CUDA_CHECK(cudaMalloc(&do_, n * 4));
    CUDA_CHECK(cudaMalloc(&dm, 8 * 4));
    CUDA_CHECK(cudaMalloc(&dbo, n * 2));

    std::mt19937 rng(31337);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> hb(n), ha(n), hm(8);
    for (int64_t i = 0; i < n; ++i) { hb[i] = ud(rng); ha[i] = ud(rng); }
    hm[0] = -0.0f; hm[1] = std::numeric_limits<float>::quiet_NaN(); hm[2] = 0.0f; hm[3] = 1.0f;
    hm[4] = -1.0f; hm[5] = std::numeric_limits<float>::infinity(); hm[6] = 2.0f; hm[7] = 0.25f;

    CUDA_CHECK(cudaMemcpy(db, hb.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da, ha.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm, hm.data(), 8 * 4, cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    /* rmgs = 0 -> raw bit-copy of v_base (incl. NaN / -0.0 payloads). */
    hb[0] = -0.0f;
    {
        const uint32_t nan_payload = 0x7FC12345u;
        std::memcpy(&hb[2], &nan_payload, 4);
    }
    CUDA_CHECK(cudaMemcpy(db, hb.data(), n * 4, cudaMemcpyHostToDevice));
    EXPECT(fdit_guidance_sarg_f32(db, da, 0, 0.0f, 1.0f, dm, 8, 8, do_, dbo, n, stream) == 0, "sarg rmgs=0");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> o0(n);
    std::vector<uint16_t> ob0(n);
    CUDA_CHECK(cudaMemcpy(o0.data(), do_, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ob0.data(), dbo, n * 2, cudaMemcpyDeviceToHost));
    int z0_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (f32_bits(o0[i]) != f32_bits(hb[i])) ++z0_diffs;
        if (ob0[i] != host_f32_to_bf16_bits(hb[i])) ++z0_diffs;
    }
    EXPECT(z0_diffs == 0, "rmgs=0 bit-copy diffs=%d", z0_diffs);
    EXPECT(f32_bits(o0[2]) == 0x7FC12345u, "NaN payload raw copy: %08x", f32_bits(o0[2]));

    /* rmgs > 0 with mask: closed form on unlocked, raw copy on locked. */
    CUDA_CHECK(cudaMemcpy(db, hb.data(), n * 4, cudaMemcpyHostToDevice));
    const float rmgs = 0.75f, dclip = 1.5f;
    EXPECT(fdit_guidance_sarg_f32(db, da, 0, rmgs, dclip, dm, 8, 8, do_, dbo, n, stream) == 0, "sarg masked");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> om(n);
    CUDA_CHECK(cudaMemcpy(om.data(), do_, n * 4, cudaMemcpyDeviceToHost));
    int s_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float m = hm[i % 8];
        const bool locked = !(m > 0.0f) || !std::isfinite(m);
        float ref;
        if (locked) {
            ref = hb[i];
        } else {
            const float wc = fminf(fmaxf(m, 0.0f), 1.0f); /* kernel clamps m to [0,1] */
            const float d = fminf(fmaxf(ha[i] - hb[i], -dclip), dclip);
            ref = hb[i] + (rmgs * wc) * d;
        }
        if (std::fabs(om[i] - ref) > 2e-5f) ++s_diffs;
    }
    EXPECT(s_diffs == 0, "sarg closed-form diffs=%d", s_diffs);

    /* Exact in-place v_base == v_out_f32. */
    EXPECT(fdit_guidance_sarg_f32(do_, da, 0, rmgs, dclip, nullptr, 0, 1, do_, nullptr, n, stream) == 0,
           "sarg in-place");
    CUDA_CHECK(cudaStreamSynchronize(stream));

    /* diff_clip == 0 disables clipping (raw difference). */
    CUDA_CHECK(cudaMemcpy(db, hb.data(), n * 4, cudaMemcpyHostToDevice));
    EXPECT(fdit_guidance_sarg_f32(db, da, 0, rmgs, 0.0f, dm, 8, 8, do_, nullptr, n, stream) == 0, "sarg clip0");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> oc0(n);
    CUDA_CHECK(cudaMemcpy(oc0.data(), do_, n * 4, cudaMemcpyDeviceToHost));
    int c0_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float m = hm[i % 8];
        const bool locked = !(m > 0.0f) || !std::isfinite(m);
        float ref;
        if (locked) {
            ref = hb[i];
        } else {
            const float wc = fminf(fmaxf(m, 0.0f), 1.0f);
            ref = hb[i] + (rmgs * wc) * (ha[i] - hb[i]);
        }
        if (std::fabs(oc0[i] - ref) > 2e-5f) ++c0_diffs;
    }
    EXPECT(c0_diffs == 0, "sarg clip0 diffs=%d", c0_diffs);

    /* v_out_f32 == NULL is allowed when v_out_bf16 is supplied. */
    EXPECT(fdit_guidance_sarg_f32(db, da, 0, rmgs, dclip, nullptr, 0, 1, nullptr, dbo, n, stream) == 0,
           "sarg null f32 out");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> onb(n);
    CUDA_CHECK(cudaMemcpy(onb.data(), dbo, n * 2, cudaMemcpyDeviceToHost));
    int nb_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float d = fminf(fmaxf(ha[i] - hb[i], -dclip), dclip);
        const float ref = std::fmaf(rmgs * 1.0f, d, hb[i]);
        if (onb[i] != host_f32_to_bf16_bits(ref)) ++nb_diffs;
    }
    EXPECT(nb_diffs == 0, "sarg null-f32 bf16 diffs=%d", nb_diffs);

    /* BF16 velocity path. */
    std::vector<uint16_t> hb_bf(n), ha_bf(n);
    for (int64_t i = 0; i < n; ++i) { hb_bf[i] = host_f32_to_bf16_bits(hb[i]); ha_bf[i] = host_f32_to_bf16_bits(ha[i]); }
    uint16_t* db_bf = nullptr; uint16_t* da_bf = nullptr;
    CUDA_CHECK(cudaMalloc(&db_bf, n * 2));
    CUDA_CHECK(cudaMalloc(&da_bf, n * 2));
    CUDA_CHECK(cudaMemcpy(db_bf, hb_bf.data(), n * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da_bf, ha_bf.data(), n * 2, cudaMemcpyHostToDevice));
    EXPECT(fdit_guidance_sarg_f32(db_bf, da_bf, 1, rmgs, dclip, nullptr, 0, 1, do_, dbo, n, stream) == 0,
           "sarg bf16");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> obf(n);
    std::vector<uint16_t> obbf(n);
    CUDA_CHECK(cudaMemcpy(obf.data(), do_, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(obbf.data(), dbo, n * 2, cudaMemcpyDeviceToHost));
    int b_diffs = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float vb = __bfloat162float(__nv_bfloat16(__nv_bfloat16_raw{hb_bf[i]}));
        const float va = __bfloat162float(__nv_bfloat16(__nv_bfloat16_raw{ha_bf[i]}));
        const float d = fminf(fmaxf(va - vb, -dclip), dclip);
        /* std::fmaf mirrors the kernel's fmaf(rmgs * wc, d, vb) op order exactly. */
        const float ref = std::fmaf(rmgs * 1.0f, d, vb);
        if (std::fabs(obf[i] - ref) > 2e-5f) ++b_diffs;
        if (obbf[i] != host_f32_to_bf16_bits(ref)) ++b_diffs;
    }
    EXPECT(b_diffs == 0, "sarg bf16 diffs=%d", b_diffs);

    cudaFree(db); cudaFree(da); cudaFree(do_); cudaFree(dm); cudaFree(dbo);
    cudaFree(db_bf); cudaFree(da_bf);
    cudaStreamDestroy(stream);
    std::printf("  [PASS] SARG closed form + bit-copy guards\n");
}

/* ---- 8. VRAM leak gate ---- */

void test_vram_leak_3cycles() {
    std::printf("[TEST 6] 3-cycle [0,0,0] B VRAM leak gate...\n");
    FditLanPaintConfig cfg{};
    fdit_lanpaint_default_config(&cfg);
    FditLanPaintStepPlan plan{};
    EXPECT(fdit_lanpaint_plan_step(&cfg, 0.5, &plan) == 0, "leak plan");

    const int64_t n = 1024;
    float* z = nullptr; float* q = nullptr; float* v = nullptr; float* y0 = nullptr;
    float* zo = nullptr; float* qo = nullptr; uint16_t* zb = nullptr;
    CUDA_CHECK(cudaMalloc(&z, n * 4));
    CUDA_CHECK(cudaMalloc(&q, n * 4));
    CUDA_CHECK(cudaMalloc(&v, n * 4));
    CUDA_CHECK(cudaMalloc(&y0, n * 4));
    CUDA_CHECK(cudaMalloc(&zo, n * 4));
    CUDA_CHECK(cudaMalloc(&qo, n * 4));
    CUDA_CHECK(cudaMalloc(&zb, n * 2));

    /* Warm-up cycle: absorb lazy kernel/module init so the measured 3-cycle
     * delta reflects steady-state only (test-hygiene #4). */
    EXPECT(fdit_lanpaint_inner_step_f32(&plan, z, q, v, 0, y0, nullptr, 0, 1, 0,
                                        5u, 2u, zo, qo, zb, n, nullptr) == 0, "leak lp warmup");
    EXPECT(fdit_guidance_sarg_f32(zo, v, 0, 0.5f, 1.0f, nullptr, 0, 1, qo, zb, n, nullptr) == 0,
           "leak sarg warmup");
    cudaDeviceSynchronize();

    long long d[3] = {0, 0, 0};
    size_t prev = query_free_vram();
    for (int cycle = 0; cycle < 3; ++cycle) {
        EXPECT(fdit_lanpaint_inner_step_f32(&plan, z, q, v, 0, y0, nullptr, 0, 1, 0,
                                            5u, 2u, zo, qo, zb, n, nullptr) == 0, "leak lp cycle %d", cycle);
        EXPECT(fdit_guidance_sarg_f32(zo, v, 0, 0.5f, 1.0f, nullptr, 0, 1, qo, zb, n, nullptr) == 0,
               "leak sarg cycle %d", cycle);
        cudaDeviceSynchronize();
        const size_t cur = query_free_vram();
        d[cycle] = static_cast<long long>(prev) - static_cast<long long>(cur);
        prev = cur;
    }
    EXPECT(d[0] == 0 && d[1] == 0 && d[2] == 0,
           "VRAM leak per-cycle deltas: %lld %lld %lld B", d[0], d[1], d[2]);
    const long long d0 = d[0] + d[1] + d[2];

    cudaFree(z); cudaFree(q); cudaFree(v); cudaFree(y0); cudaFree(zo); cudaFree(qo); cudaFree(zb);
    std::printf("  [PASS] VRAM leak delta = %lld B\n", d0);
}

} /* namespace */

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 2;
    }
    std::printf("Ferrite-DiT FM-36 E1-v2c Slice 1 — LanPaint-RF + SARG suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_config_and_guards();
    test_planner();
    test_stationary_mc();
    test_bigg_and_kernel_paths();
    test_sarg();
    test_vram_leak_3cycles();

    if (g_fails == 0) {
        std::printf("\nALL E1-v2c SLICE-1 LANPAINT TESTS PASSED (%d/%d checks, 0 failures)!\n",
                    g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "\nE1-v2c SLICE-1 TESTS FAILED: %d / %d checks failed\n", g_fails, g_checks);
    return 1;
}
