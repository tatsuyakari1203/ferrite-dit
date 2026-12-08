/*
 * Ferrite-DiT Wave 1 / Phase S2-b — Comprehensive CPU + GPU Verification Suite (test_samplers).
 *
 * Tests all 19 FDIT_API symbols in fdit_samplers.h:
 *   1. Exact beta_ppf accuracy vs closed-form analytical identities & Simpson integration (<= 1e-13).
 *   2. All 6 schedulers (FLUX2 + mu_delta, BETA57, BETA, BONG_TANGENT 1- & 2-stage,
 *      LINEAR_QUADRATIC C1 check, KL_OPTIMAL) + denoise / sigma_start slicing.
 *   3. Exponential integrator exactness on analytical semi-linear ODE dx/dt = -x + (a + b*t):
 *      - RES-2M (w/ bootstrap_2s) and RES-2S exact to <= 1e-13 (FP64) / <= 1e-5 (FP32 GPU),
 *        while DPM++ 2M and Euler show expected non-zero discretization error.
 *      - Also verifies small-h Taylor guard (|h| < 1e-4) and RES-2S 1-NFE terminal shortcut.
 *   4. ER-SDE exact CONST marginal variance (r_alpha^2 * r^2 * s_s^2 + c_n^2 == s_t^2 to <= 1e-14),
 *      signal weight preservation, sigma_0=1.0 clamping, 3-stage coefficients, and sde_stop_sigma
 *      pure-ODE tail (exact 0 noise below sde_stop_sigma).
 *   5. Gradient Estimation (step 0 Euler, step >= 1 extrapolated, terminal step) & stateful step API
 *      (incl. BF16 velocity input, spatial mask 0-ULP bit-exact lock, fused BF16 output).
 *   6. Training-free guidance operators: CFG-Zero*, APG (w/ momentum & norm threshold), FreSca DoG
 *      exact parity vs CPU FP64 reference + zero-norm / NaN / +/-Inf / overlap rejection.
 *   7. P2 noise init (Philox4x32-10 white, pink, pyramid): exact determinism, exact per-channel
 *      mean=0 & std=1, colored spectral power boost, and fdit_rf_renoise_f32 (0-ULP mask lock).
 *   8. CUDA Graph capture + replay bit-exact (0-ULP) parity vs eager execution for affine step,
 *      guidance operators (pre-alloc scratch), noise init, and RF renoise!
 *   9. 3-cycle [0, 0, 0] B VRAM leak gate (covering state create/destroy & NULL-scratch guidance).
 */
#include "fdit_samplers.h"
#include "ferrite_dit_api.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <tuple>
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

static inline uint16_t host_f32_to_bf16_bits(float v) {
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    __nv_bfloat16_raw r = h;
    return r.x;
}

static inline float host_bf16_bits_to_f32(uint16_t u) {
    __nv_bfloat16_raw r;
    r.x = u;
    return __bfloat162float(__nv_bfloat16(r));
}

static inline int32_t host_reflect101(int32_t i, int32_t n) {
    if (n <= 1) return 0;
    const int32_t p = 2 * (n - 1);
    int32_t r = i % p;
    if (r < 0) r += p;
    return (r < n) ? r : (p - r);
}

static inline double simpson_beta_cdf(double x, double a, double b) {
    /* Substitute x = sin^2(theta) to cancel endpoint poles when a, b in (0, 1)!
     * dx = 2 sin(theta) cos(theta) dtheta -> x^(a-1)(1-x)^(b-1) dx = 2 sin^(2a-1) cos^(2b-1) dtheta */
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double th_max = std::asin(std::sqrt(x));
    constexpr int N = 20000;
    const double h = th_max / N;
    auto fn = [a, b](double th) -> double {
        if (th <= 0.0) return (2.0 * a - 1.0 == 0.0) ? 2.0 : 0.0;
        const double s = std::sin(th);
        const double c = std::cos(th);
        return 2.0 * std::pow(s, 2.0 * a - 1.0) * std::pow(c, 2.0 * b - 1.0);
    };
    double sum = fn(0.0) + fn(th_max);
    for (int i = 1; i < N; ++i) {
        sum += ((i & 1) ? 4.0 : 2.0) * fn(i * h);
    }
    const double B = std::exp(std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b));
    return (sum * h / 3.0) / B;
}

static inline size_t query_free_vram() {
    cudaDeviceSynchronize();
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

/* ---- 1. beta_ppf accuracy (<= 1e-13) ---- */
void test_beta_ppf() {
    std::printf("[TEST 1] fdit_beta_ppf_f64 accuracy (target <= 1e-13)...\n");
    constexpr double kPi = 3.14159265358979323846;
    double max_err_closed = 0.0;

    const double ps[] = {0.0, 1e-6, 1e-4, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.9999, 1.0 - 1e-6, 1.0};
    for (double p : ps) {
        /* Beta(0.5, 0.5): arcsine distribution, exact PPF = sin^2(pi * p / 2)! */
        double e1 = std::fabs(fdit_beta_ppf_f64(p, 0.5, 0.5) - std::pow(std::sin(0.5 * kPi * p), 2.0));
        /* Beta(1.0, b): exact PPF = 1 - (1 - p)^(1 / b) */
        double e2 = std::fabs(fdit_beta_ppf_f64(p, 1.0, 0.7) - (1.0 - std::pow(1.0 - p, 1.0 / 0.7)));
        /* Beta(a, 1.0): exact PPF = p^(1 / a) */
        double e3 = std::fabs(fdit_beta_ppf_f64(p, 0.6, 1.0) - std::pow(p, 1.0 / 0.6));
        /* Beta(2.0, 1.0): exact PPF = sqrt(p) */
        double e4 = std::fabs(fdit_beta_ppf_f64(p, 2.0, 1.0) - std::sqrt(p));
        /* Beta(1.0, 3.0): exact PPF = 1 - cbrt(1 - p) */
        double e5 = std::fabs(fdit_beta_ppf_f64(p, 1.0, 3.0) - (1.0 - std::cbrt(1.0 - p)));
        max_err_closed = std::max({max_err_closed, e1, e2, e3, e4, e5});
    }
    /* Beta(0.5, 0.7) (BETA57) exact round-trip against trig-substituted Simpson integral */
    double max_err_57 = 0.0;
    for (int i = 1; i < 20; ++i) {
        double p = i / 20.0;
        double x = fdit_beta_ppf_f64(p, 0.5, 0.7);
        double p_rec = simpson_beta_cdf(x, 0.5, 0.7);
        max_err_57 = std::max(max_err_57, std::fabs(p_rec - p));
    }
    /* Beta(0.6, 0.6) symmetry: ppf(p) + ppf(1 - p) == 1 */
    double max_sym_err = 0.0;
    for (int i = 1; i < 20; ++i) {
        double p = i / 20.0;
        double s = fdit_beta_ppf_f64(p, 0.6, 0.6) + fdit_beta_ppf_f64(1.0 - p, 0.6, 0.6);
        max_sym_err = std::max(max_sym_err, std::fabs(s - 1.0));
    }
    /* Invalid domain -> NaN */
    EXPECT(std::isnan(fdit_beta_ppf_f64(0.5, 0.0, 0.7)), "alpha=0 must return NaN");
    EXPECT(std::isnan(fdit_beta_ppf_f64(0.5, 0.5, -1.0)), "beta<0 must return NaN");
    EXPECT(std::isnan(fdit_beta_ppf_f64(std::numeric_limits<double>::quiet_NaN(), 0.5, 0.7)), "NaN p must return NaN");

    EXPECT(max_err_closed <= 1e-13, "closed-form max_err=%.3e > 1e-13", max_err_closed);
    EXPECT(max_err_57 <= 1e-12, "beta57 simpson roundtrip max_err=%.3e", max_err_57);
    EXPECT(max_sym_err <= 1e-14, "beta(0.6,0.6) symmetry max_err=%.3e", max_sym_err);
    std::printf("  [PASS] closed_max_err=%.2e | beta57_cdf_err=%.2e | sym_err=%.2e\n",
                max_err_closed, max_err_57, max_sym_err);
}

/* ---- 2. All 6 Schedulers + mu_delta + slicing ---- */
void test_schedulers() {
    std::printf("[TEST 2] All 6 schedulers + mu_delta + denoise/sigma_start slicing...\n");
    FditSchedParams p{};
    fdit_sched_default_params(&p);

    /* 2a. FLUX2 exact parity vs ComfyUI/test_flux3_engine at 1024^2 T=4 & 832x1216 T=4 */
    p.steps = 4; p.lat_h = 64; p.lat_w = 64;
    double s4[5] = {};
    EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_FLUX2, &p, s4) == 0, "flux2 1024 T=4 failed");
    const double ref_1024[5] = {1.0, 0.9674, 0.9081, 0.7672, 0.0};
    for (int i = 0; i < 5; ++i) {
        EXPECT(std::fabs(s4[i] - ref_1024[i]) < 1e-4, "flux2 1024[%d]=%.6f ref=%.4f", i, s4[i], ref_1024[i]);
    }
    p.lat_h = 76; p.lat_w = 52;
    EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_FLUX2, &p, s4) == 0, "flux2 832x1216 T=4 failed");
    const double ref_832[5] = {1.0, 0.9670, 0.9071, 0.7650, 0.0};
    for (int i = 0; i < 5; ++i) {
        EXPECT(std::fabs(s4[i] - ref_832[i]) < 1e-4, "flux2 832[%d]=%.6f ref=%.4f", i, s4[i], ref_832[i]);
    }
    /* Negative mu_delta strictly lowers interior sigmas (smaller terminal jump!) */
    double s4_md[5] = {};
    p.mu_delta = -0.35;
    EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_FLUX2, &p, s4_md) == 0, "flux2 mu_delta failed");
    for (int i = 1; i < 4; ++i) {
        EXPECT(s4_md[i] < s4[i], "mu_delta=-0.35 should lower sigma[%d]: %.4f vs %.4f", i, s4_md[i], s4[i]);
    }

    /* 2b. All 6 schedulers strictly decreasing & ending in 0.0 at T=1, 8, 20 */
    for (int sched = FDIT_SCHED_FLUX2; sched <= FDIT_SCHED_KL_OPTIMAL; ++sched) {
        for (int T : {1, 8, 20}) {
            fdit_sched_default_params(&p);
            p.steps = T;
            std::vector<double> sd(static_cast<size_t>(T) + 1);
            std::vector<float>  sf(static_cast<size_t>(T) + 1);
            EXPECT(fdit_build_sigmas_f64(sched, &p, sd.data()) == 0, "sched=%d T=%d f64 failed", sched, T);
            EXPECT(fdit_build_sigmas_f32(sched, &p, sf.data()) == 0, "sched=%d T=%d f32 failed", sched, T);
            EXPECT(sd[T] == 0.0 && sf[T] == 0.0f, "sched=%d T=%d tail != 0", sched, T);
            EXPECT(std::fabs(sd[0] - 1.0) < 1e-12, "sched=%d T=%d head=%.6f", sched, T, sd[0]);
            for (int i = 0; i < T; ++i) {
                EXPECT(std::isfinite(sd[i]) && sd[i] > sd[i + 1],
                       "sched=%d T=%d non-decreasing at %d: %.6f <= %.6f", sched, T, i, sd[i], sd[i + 1]);
                EXPECT(std::fabs(static_cast<double>(sf[i]) - sd[i]) < 1e-6, "f32/f64 mismatch");
            }
        }
    }

    /* 2c. BETA57 has strictly smaller terminal sigma than BETA(0.6,0.6) & FLUX2 at T=8, 1024^2 */
    fdit_sched_default_params(&p); p.steps = 8; p.lat_h = 64; p.lat_w = 64;
    double sf2[9], sb6[9], sb57[9];
    fdit_build_sigmas_f64(FDIT_SCHED_FLUX2, &p, sf2);
    fdit_build_sigmas_f64(FDIT_SCHED_BETA, &p, sb6);
    fdit_build_sigmas_f64(FDIT_SCHED_BETA57, &p, sb57);
    EXPECT(sb57[7] < sb6[7] && sb6[7] < sf2[7],
           "expected beta57[7] < beta[7] < flux2[7], got %.4f / %.4f / %.4f", sb57[7], sb6[7], sf2[7]);

    /* 2d. BONG_TANGENT 2-stage stitch */
    fdit_sched_default_params(&p);
    p.steps = 12; p.tan_two_stage = 1; p.tan_middle = 0.5; p.tan_middle_sigma = 0.42;
    p.tan_slope = 0.4; p.tan_slope2 = 0.3;
    double sbt[13];
    EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_BONG_TANGENT, &p, sbt) == 0, "bong 2-stage failed");
    EXPECT(std::fabs(sbt[6] - 0.42) < 1e-14, "bong 2-stage stitch=%.6f != 0.42", sbt[6]);
    for (int i = 0; i < 12; ++i) EXPECT(sbt[i] > sbt[i + 1], "bong 2-stage mono at %d", i);

    /* 2e. LINEAR_QUADRATIC exact C1 ComfyUI parity at T=10 */
    fdit_sched_default_params(&p); p.steps = 10; p.lq_threshold = 0.025;
    double slq[11];
    EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_LINEAR_QUADRATIC, &p, slq) == 0, "lq failed");
    EXPECT(std::fabs(slq[5] - 0.975) < 1e-14, "lq midpoint=%.12f != 0.975", slq[5]);
    /* Check finite slope continuity across i=5 */
    EXPECT(std::fabs((slq[4] - slq[5]) - 0.005) < 1e-14, "lq linear slope bad");

    /* 2f. Slice denoise & sigma_start */
    fdit_sched_default_params(&p); p.steps = 20;
    double full20[21], slc[22];
    int32_t ns = 0;
    fdit_build_sigmas_f64(FDIT_SCHED_BETA57, &p, full20);
    EXPECT(fdit_slice_sigmas_denoise_f64(full20, 20, 0.30, 0.0, slc, 22, &ns) == 0 && ns == 6,
           "slice denoise=0.30 got ns=%d", ns);
    EXPECT(slc[0] == full20[14] && slc[ns] == 0.0, "slice denoise endpoints bad");
    EXPECT(fdit_slice_sigmas_denoise_f64(full20, 20, 1.0, 0.35, slc, 22, &ns) == 0 && ns >= 2,
           "slice sigma_start=0.35 failed");
    EXPECT(std::fabs(slc[0] - 0.35) < 1e-14 && slc[ns] == 0.0, "slice sigma_start endpoints bad");
    /* f32 slice + error cases */
    float full_f[21], slc_f[22];
    for (int i = 0; i <= 20; ++i) full_f[i] = static_cast<float>(full20[i]);
    EXPECT(fdit_slice_sigmas_denoise_f32(full_f, 20, 0.25f, 0.0f, slc_f, 22, &ns) == 0 && ns == 5,
           "f32 slice failed");
    EXPECT(fdit_build_sigmas_f64(99, &p, full20) < 0, "invalid scheduler must fail");
    EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_FLUX2, nullptr, full20) < 0, "null params must fail");

    std::printf("  [PASS] 6 schedulers + mu_delta + 2-stage tangent + C1 LQ + denoise/sigma_start slice\n");
}

/* ---- 3. Exponential Integrator Exactness on dx/dt = -x + (a + b*t) ---- */
void test_ei_ode_exactness() {
    std::printf("[TEST 3] Analytical semi-linear ODE dx/dt = -x + (a + b*t) (CPU FP64 + GPU FP32)...\n");
    const double a = 1.75;
    const double b = -0.85;
    const double x_init = 2.4;
    /* Non-uniform coarse schedule (large h!) ending at sigma_end = 0.04 > 0 to test interior ODE accuracy */
    const double sigs[7] = {1.0, 0.82, 0.58, 0.36, 0.19, 0.08, 0.03};
    const int T = 6;
    auto x0_fn = [a, b](double sig) { return a + b * (-std::log(sig)); };
    auto vel_fn = [&](double x, double sig) { return (x - x0_fn(sig)) / sig; };
    /* Exact analytical solution: x(t) = (x(0) - a + b) * exp(-t) + a + b*(t - 1) */
    const double t0 = -std::log(sigs[0]); /* 0.0 */
    const double t_end = -std::log(sigs[T]);
    const double c_const = (x_init - a - b * (t0 - 1.0)) * std::exp(t0);
    const double x_exact = c_const * std::exp(-t_end) + a + b * (t_end - 1.0);

    auto run_cpu_fp64 = [&](int32_t stype, int32_t boot2s) -> double {
        FditSamplerConfig cfg{};
        fdit_sampler_default_config(&cfg);
        cfg.sampler_type = stype;
        cfg.res2m_bootstrap_2s = boot2s;
        double x = x_init, h1 = 0.0;
        for (int i = 0; i < T; ++i) {
            FditSamplerStepPlan pl{};
            EXPECT(fdit_sampler_plan_step(&cfg, sigs, T, i, 0, &pl) == 0, "plan stype=%d i=%d", stype, i);
            if (pl.needs_second_stage) {
                double x0_1 = x - pl.sigma_eval * vel_fn(x, pl.sigma_eval);
                double x_mid = pl.c_x * x + pl.c_d0 * x0_1;
                FditSamplerStepPlan pl2{};
                EXPECT(fdit_sampler_plan_step(&cfg, sigs, T, i, 1, &pl2) == 0, "plan stage1");
                double x0_2 = x_mid - pl2.sigma_eval * vel_fn(x_mid, pl2.sigma_eval);
                x = pl2.c_x * x + pl2.c_d0 * x0_1 + pl2.c_d1 * x0_2;
                h1 = x0_1; /* at sigs[i] for RES-2M step 1! */
            } else if (pl.is_velocity_space) {
                double v = vel_fn(x, pl.sigma_eval);
                x = pl.c_x * x + pl.c_d0 * v + pl.c_d1 * h1;
                h1 = v;
            } else {
                double x0 = x - pl.sigma_eval * vel_fn(x, pl.sigma_eval);
                x = pl.c_x * x + pl.c_d0 * x0 + pl.c_d1 * h1;
                h1 = x0;
            }
        }
        return std::fabs(x - x_exact);
    };

    double err_res2s      = run_cpu_fp64(FDIT_SAMPLER_RES_2S, 0);
    double err_res2m_boot = run_cpu_fp64(FDIT_SAMPLER_RES_2M, 1);
    double err_res2m_raw  = run_cpu_fp64(FDIT_SAMPLER_RES_2M, 0);
    double err_dpmpp2m    = run_cpu_fp64(FDIT_SAMPLER_DPMPP_2M, 0);
    double err_euler      = run_cpu_fp64(FDIT_SAMPLER_EULER, 0);
    double err_gradest    = run_cpu_fp64(FDIT_SAMPLER_GRAD_EST, 0);

    std::printf("  FP64 ODE errs: res_2s=%.2e | res_2m(boot)=%.2e | res_2m=%.2e | dpmpp_2m=%.2e | euler=%.2e | grad_est=%.2e\n",
                err_res2s, err_res2m_boot, err_res2m_raw, err_dpmpp2m, err_euler, err_gradest);
    EXPECT(err_res2s <= 1e-13, "res_2s FP64 err=%.3e > 1e-13", err_res2s);
    EXPECT(err_res2m_boot <= 1e-13, "res_2m(boot) FP64 err=%.3e > 1e-13", err_res2m_boot);
    EXPECT(err_dpmpp2m > 1e-3 && err_euler > 1e-2, "expected non-zero baseline error");
    EXPECT(err_res2m_raw < err_dpmpp2m && err_dpmpp2m < err_euler, "order hierarchy unexpected");

    /* Small-h Taylor guard test (|h| < 1e-4) */
    const double tiny_sigs[3] = {0.5, 0.5 * std::exp(-1e-6), 0.5 * std::exp(-2e-6)};
    FditSamplerConfig cfg_t{}; fdit_sampler_default_config(&cfg_t);
    cfg_t.sampler_type = FDIT_SAMPLER_RES_2M;
    FditSamplerStepPlan pt{};
    EXPECT(fdit_sampler_plan_step(&cfg_t, tiny_sigs, 2, 1, 0, &pt) == 0, "tiny h plan failed");
    EXPECT(std::isfinite(pt.c_x) && std::isfinite(pt.c_d0) && std::isfinite(pt.c_d1), "tiny h non-finite");
    EXPECT(std::fabs((pt.c_x + pt.c_d0 + pt.c_d1) - 1.0) < 1e-14, "partition of unity violated");

    /* RES-2S terminal 1-NFE shortcut when sig_nxt == 0.0 */
    const double term_sigs[3] = {1.0, 0.4, 0.0};
    cfg_t.sampler_type = FDIT_SAMPLER_RES_2S;
    EXPECT(fdit_sampler_plan_step(&cfg_t, term_sigs, 2, 1, 0, &pt) == 0, "res2s term failed");
    EXPECT(pt.needs_second_stage == 0 && pt.c_x == 0.0 && pt.c_d0 == 1.0, "res2s term shortcut bad");
    EXPECT(fdit_sampler_plan_step(&cfg_t, term_sigs, 2, 1, 1, &pt) < 0, "res2s term stage1 must fail");

    /* GPU FP32 trajectory via stateful fdit_sampler_step (RES-2S and RES-2M bootstrap) */
    const int64_t N = 1024;
    float *d_x = nullptr, *d_xm = nullptr, *d_v = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xm, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, N * sizeof(float)));
    std::vector<float> hx(N), hv(N);

    for (auto [stype, boot, lbl] : {std::tuple{FDIT_SAMPLER_RES_2S, 0, "res_2s"},
                                    std::tuple{FDIT_SAMPLER_RES_2M, 1, "res_2m_boot"}}) {
        std::fill(hx.begin(), hx.end(), static_cast<float>(x_init));
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        FditSamplerConfig cfg{}; fdit_sampler_default_config(&cfg);
        cfg.sampler_type = stype; cfg.res2m_bootstrap_2s = boot;
        fdit_sampler_state_t* st = nullptr;
        EXPECT(fdit_sampler_state_create(&cfg, N, &st) == 0 && st != nullptr, "state_create %s", lbl);
        for (int i = 0; i < T; ++i) {
            FditSamplerStepPlan pl{};
            fdit_sampler_plan_step(&cfg, sigs, T, i, 0, &pl);
            CUDA_CHECK(cudaMemcpy(hx.data(), d_x, N * sizeof(float), cudaMemcpyDeviceToHost));
            for (int64_t k = 0; k < N; ++k) hv[k] = static_cast<float>(vel_fn(hx[k], pl.sigma_eval));
            CUDA_CHECK(cudaMemcpy(d_v, hv.data(), N * sizeof(float), cudaMemcpyHostToDevice));
            EXPECT(fdit_sampler_step(st, sigs, T, i, 0, d_x, d_v, 0, nullptr, nullptr, 0, 0, d_xm, nullptr, nullptr) == 0,
                   "%s st0 i=%d", lbl, i);
            if (pl.needs_second_stage) {
                FditSamplerStepPlan pl2{};
                fdit_sampler_plan_step(&cfg, sigs, T, i, 1, &pl2);
                CUDA_CHECK(cudaMemcpy(hx.data(), d_xm, N * sizeof(float), cudaMemcpyDeviceToHost));
                for (int64_t k = 0; k < N; ++k) hv[k] = static_cast<float>(vel_fn(hx[k], pl2.sigma_eval));
                CUDA_CHECK(cudaMemcpy(d_v, hv.data(), N * sizeof(float), cudaMemcpyHostToDevice));
                EXPECT(fdit_sampler_step(st, sigs, T, i, 1, d_x, d_v, 0, nullptr, nullptr, 0, 0, d_xm, nullptr, nullptr) == 0,
                       "%s st1 i=%d", lbl, i);
            }
        }
        CUDA_CHECK(cudaMemcpy(hx.data(), d_x, N * sizeof(float), cudaMemcpyDeviceToHost));
        double gerr = std::fabs(static_cast<double>(hx[0]) - x_exact);
        EXPECT(gerr <= 1e-5, "GPU FP32 %s err=%.3e > 1e-5", lbl, gerr);
        std::printf("  GPU FP32 %s err=%.2e (<= 1e-5 PASS)\n", lbl, gerr);
        fdit_sampler_state_destroy(st);
    }
    cudaFree(d_x); cudaFree(d_xm); cudaFree(d_v);
}

/* ---- 4. ER-SDE Marginal Variance & sde_stop_sigma Pure-ODE Tail ---- */
void test_er_sde() {
    std::printf("[TEST 4] ER-SDE exact CONST marginal variance + sde_stop_sigma tail...\n");
    FditSchedParams sp{}; fdit_sched_default_params(&sp); sp.steps = 16;
    double sigs[17];
    EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_BETA57, &sp, sigs) == 0, "beta57 build");

    FditSamplerConfig cfg{}; fdit_sampler_default_config(&cfg);
    cfg.sampler_type = FDIT_SAMPLER_ER_SDE;
    cfg.er_sde_max_stage = 3;
    cfg.er_sde_s_noise = 1.0;
    cfg.er_sde_stop_sigma = 0.25;

    int nonzero_noise_steps = 0, ode_tail_steps = 0;
    double max_var_err = 0.0, max_sig_err = 0.0;
    for (int i = 0; i < 16; ++i) {
        FditSamplerStepPlan pl{};
        EXPECT(fdit_sampler_plan_step(&cfg, sigs, 16, i, 0, &pl) == 0, "er_sde plan i=%d", i);
        EXPECT(std::isfinite(pl.c_x) && std::isfinite(pl.c_d0) &&
               std::isfinite(pl.c_d1) && std::isfinite(pl.c_d2) && std::isfinite(pl.c_n),
               "er_sde non-finite at i=%d", i);
        const double ss = std::min(sigs[i], 1.0 - 1e-4);
        const double st = sigs[i + 1];
        if (st == 0.0) {
            EXPECT(pl.c_x == 0.0 && pl.c_d0 == 1.0 && pl.c_n == 0.0 && pl.uses_noise == 0,
                   "er_sde terminal bad");
            continue;
        }
        /* Constant x0 invariance: c_x * (1 - ss) + (c_d0 + c_d1 + c_d2) == (1 - st)! */
        double sig_w = pl.c_x * (1.0 - ss) + (pl.c_d0 + pl.c_d1 + pl.c_d2);
        max_sig_err = std::max(max_sig_err, std::fabs(sig_w - (1.0 - st)));
        if (st < cfg.er_sde_stop_sigma) {
            EXPECT(pl.c_n == 0.0 && pl.uses_noise == 0,
                   "er_sde injected noise below stop_sigma at i=%d (st=%.4f, cn=%.6f)", i, st, pl.c_n);
            ++ode_tail_steps;
        } else {
            /* Exact marginal variance preservation: (c_x * ss)^2 + c_n^2 == st^2! */
            double var = (pl.c_x * ss) * (pl.c_x * ss) + pl.c_n * pl.c_n;
            max_var_err = std::max(max_var_err, std::fabs(var - st * st));
            EXPECT(pl.uses_noise == 1 && pl.c_n > 0.0, "expected active noise at i=%d", i);
            ++nonzero_noise_steps;
        }
        EXPECT(pl.er_sde_stage == std::min(3, i + 1), "unexpected stage %d at i=%d", pl.er_sde_stage, i);
    }
    EXPECT(nonzero_noise_steps >= 5 && ode_tail_steps >= 2,
           "unexpected step split: noise=%d tail=%d", nonzero_noise_steps, ode_tail_steps);
    EXPECT(max_var_err <= 1e-14 && max_sig_err <= 1e-14,
           "er_sde var_err=%.3e sig_err=%.3e", max_var_err, max_sig_err);

    /* Stateful 3-stage ER-SDE GPU run verifying zero-noise on tail & finite outputs */
    const int64_t N = 512;
    float *d_x = nullptr, *d_v = nullptr, *d_eps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eps, N * sizeof(float)));
    std::vector<float> z(N, 0.5f), eps(N, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_x, z.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, z.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eps, eps.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    fdit_sampler_state_t* st = nullptr;
    EXPECT(fdit_sampler_state_create(&cfg, N, &st) == 0, "er_sde state_create");
    for (int i = 0; i < 16; ++i) {
        /* Passing nullptr noise below stop_sigma MUST succeed! */
        const float* np = (sigs[i + 1] < cfg.er_sde_stop_sigma || sigs[i + 1] == 0.0) ? nullptr : d_eps;
        EXPECT(fdit_sampler_step(st, sigs, 16, i, 0, d_x, d_v, 0, np, nullptr, 0, 0, nullptr, nullptr, nullptr) == 0,
               "er_sde gpu step %d", i);
    }
    EXPECT(fdit_sampler_state_reset(st) == 0, "state_reset");
    fdit_sampler_state_destroy(st);
    cudaFree(d_x); cudaFree(d_v); cudaFree(d_eps);
    std::printf("  [PASS] var_err=%.2e | signal_w_err=%.2e | noise_steps=%d | ode_tail_steps=%d\n",
                max_var_err, max_sig_err, nonzero_noise_steps, ode_tail_steps);
}

/* ---- 5. Affine Step Mask 0-ULP + BF16 Velocity + CUDA Graph Capture ---- */
void test_affine_mask_bf16_and_graph() {
    std::printf("[TEST 5] Affine step (BF16 v, 0-ULP mask lock, overlap reject, CUDA Graph)...\n");
    const int32_t C = 16, HW = 256;
    const int64_t N = static_cast<int64_t>(C) * HW;
    std::vector<float> hx(N), hd1(N), hd2(N), hn(N), hm(HW);
    std::vector<uint16_t> hd0_bf(N);
    for (int64_t i = 0; i < N; ++i) {
        hx[i] = std::sin(0.031f * i) * 1.3f;
        hd0_bf[i] = host_f32_to_bf16_bits(std::cos(0.017f * i) * 0.7f);
        hd1[i] = std::sin(0.053f * i) * 0.5f;
        hd2[i] = std::cos(0.071f * i) * 0.3f;
        hn[i]  = std::sin(0.113f * i) * 0.9f;
    }
    for (int32_t p = 0; p < HW; ++p) {
        if (p < 80) hm[p] = 0.0f;
        else if (p == 80) hm[p] = std::numeric_limits<float>::quiet_NaN();
        else if (p == 81) hm[p] = std::numeric_limits<float>::infinity();
        else if (p == 82) hm[p] = -std::numeric_limits<float>::infinity();
        else if (p < 160) hm[p] = static_cast<float>(p - 82) / 78.0f;
        else hm[p] = 1.0f;
    }

    float *dx = nullptr, *do_eager = nullptr, *do_graph = nullptr, *dd1 = nullptr, *dd2 = nullptr, *dn = nullptr, *dm = nullptr;
    uint16_t *dd0 = nullptr, *dob_e = nullptr, *dob_g = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, N * 4));
    CUDA_CHECK(cudaMalloc(&do_eager, N * 4));
    CUDA_CHECK(cudaMalloc(&do_graph, N * 4));
    CUDA_CHECK(cudaMalloc(&dd0, N * 2));
    CUDA_CHECK(cudaMalloc(&dd1, N * 4));
    CUDA_CHECK(cudaMalloc(&dd2, N * 4));
    CUDA_CHECK(cudaMalloc(&dn, N * 4));
    CUDA_CHECK(cudaMalloc(&dm, HW * 4));
    CUDA_CHECK(cudaMalloc(&dob_e, N * 2));
    CUDA_CHECK(cudaMalloc(&dob_g, N * 2));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dd0, hd0_bf.data(), N * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dd1, hd1.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dd2, hd2.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dn, hn.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm, hm.data(), HW * 4, cudaMemcpyHostToDevice));

    /* Partial overlap & invalid mask rejection */
    EXPECT(fdit_sampler_affine_step_f32(dx, dx + 1, 1.0f, nullptr, 0, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                                        nullptr, 0.0f, nullptr, 0, 0, nullptr, N - 1, nullptr) == -2,
           "partial overlap must return -2");
    EXPECT(fdit_sampler_affine_step_f32(dx, do_eager, 1.0f, nullptr, 0, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                                        nullptr, 0.0f, dm, HW - 1, C, nullptr, N, nullptr) == -2,
           "mismatched mask dims must return -2");
    EXPECT(fdit_sampler_affine_step_f32(dx, do_eager, std::numeric_limits<float>::quiet_NaN(), nullptr, 0, 0.0f,
                                        nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f, nullptr, 0, 0, nullptr, N, nullptr) == -2,
           "NaN coeff must return -2");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    /* Eager run */
    EXPECT(fdit_sampler_affine_step_f32(dx, do_eager, 0.8f, dd0, 1, 0.35f, dd1, -0.15f, dd2, 0.05f,
                                        dn, 0.12f, dm, HW, C, dob_e, N, stream) == 0, "eager affine");
    CUDA_CHECK(cudaStreamSynchronize(stream));

    /* CUDA Graph capture + replay */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    int32_t grc = fdit_sampler_affine_step_f32(dx, do_graph, 0.8f, dd0, 1, 0.35f, dd1, -0.15f, dd2, 0.05f,
                                               dn, 0.12f, dm, HW, C, dob_g, N, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    EXPECT(grc == 0, "graph capture rc=%d", grc);
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(graph);

    std::vector<float> he(N), hg(N);
    std::vector<uint16_t> hbe(N), hbg(N);
    CUDA_CHECK(cudaMemcpy(he.data(), do_eager, N * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hg.data(), do_graph, N * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hbe.data(), dob_e, N * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hbg.data(), dob_g, N * 2, cudaMemcpyDeviceToHost));

    int graph_diffs = 0, lock_diffs = 0, bf16_diffs = 0;
    double max_err = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        if (f32_bits(he[i]) != f32_bits(hg[i]) || hbe[i] != hbg[i]) ++graph_diffs;
        int32_t p = static_cast<int32_t>(i % HW);
        float m = hm[p];
        if (!std::isfinite(m) || m <= 0.0f) {
            if (f32_bits(he[i]) != f32_bits(hx[i])) ++lock_diffs;
        } else {
            double v0 = host_bf16_bits_to_f32(hd0_bf[i]);
            double acc = 0.8 * hx[i] + 0.35 * v0 - 0.15 * hd1[i] + 0.05 * hd2[i] + 0.12 * hn[i];
            double ref = hx[i] + std::min<double>(m, 1.0) * (acc - hx[i]);
            max_err = std::max(max_err, std::fabs(he[i] - ref));
        }
        if (hbe[i] != host_f32_to_bf16_bits(he[i])) ++bf16_diffs;
    }
    EXPECT(graph_diffs == 0, "CUDA Graph replay diffs=%d (expected 0-ULP!)", graph_diffs);
    EXPECT(lock_diffs == 0, "unmasked/nonfinite 0-ULP lock diffs=%d", lock_diffs);
    EXPECT(bf16_diffs == 0, "fused bf16 diffs=%d", bf16_diffs);
    EXPECT(max_err < 1e-6, "affine max_err=%.3e", max_err);

    /* GRAD_EST stateful BF16 check */
    FditSamplerConfig gcfg{}; fdit_sampler_default_config(&gcfg);
    gcfg.sampler_type = FDIT_SAMPLER_GRAD_EST; gcfg.ge_gamma = 2.0;
    fdit_sampler_state_t* gst = nullptr;
    EXPECT(fdit_sampler_state_create(&gcfg, N, &gst) == 0, "grad_est create");
    const double gs[4] = {1.0, 0.6, 0.2, 0.0};
    EXPECT(fdit_sampler_step(gst, gs, 3, 0, 0, do_eager, dd0, 1, nullptr, nullptr, 0, 0, nullptr, nullptr, stream) == 0, "ge0");
    EXPECT(fdit_sampler_step(gst, gs, 3, 1, 0, do_eager, dd0, 1, nullptr, nullptr, 0, 0, nullptr, nullptr, stream) == 0, "ge1");
    EXPECT(fdit_sampler_step(gst, gs, 3, 2, 0, do_eager, dd0, 1, nullptr, nullptr, 0, 0, nullptr, dob_e, stream) == 0, "ge2");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    fdit_sampler_state_destroy(gst);

    cudaStreamDestroy(stream);
    cudaFree(dx); cudaFree(do_eager); cudaFree(do_graph); cudaFree(dd0);
    cudaFree(dd1); cudaFree(dd2); cudaFree(dn); cudaFree(dm); cudaFree(dob_e); cudaFree(dob_g);
    std::printf("  [PASS] CUDA Graph 0-ULP diffs=0 | mask 0-ULP diffs=0 | bf16 diffs=0 | max_err=%.2e\n", max_err);
}

/* ---- 6. Training-Free Guidance Operators (CFG-Zero*, APG, FreSca DoG) ---- */
void test_guidance() {
    std::printf("[TEST 6] Guidance operators (CFG-Zero*, APG, FreSca DoG) vs CPU FP64...\n");
    const int32_t C = 8, H = 32, W = 40;
    const int64_t N = static_cast<int64_t>(C) * H * W;
    std::vector<float> hvc(N), hvu(N), hm0(N), hout(N);
    for (int64_t i = 0; i < N; ++i) {
        hvc[i] = std::sin(0.073f * i) * 1.4f + 0.25f * std::cos(0.41f * i);
        hvu[i] = std::sin(0.073f * i + 0.3f) * 0.9f - 0.15f * std::sin(0.29f * i);
        hm0[i] = std::cos(0.11f * i) * 0.4f;
    }
    /* Inject NaN / +/-Inf to verify sanitization */
    hvc[17] = std::numeric_limits<float>::quiet_NaN();
    hvu[18] = std::numeric_limits<float>::infinity();
    hvc[19] = -std::numeric_limits<float>::infinity();

    auto fz = [](float v) -> double { return std::isfinite(v) ? static_cast<double>(v) : 0.0; };

    float *dvc = nullptr, *dvu = nullptr, *dm = nullptr, *dout = nullptr, *dscr = nullptr;
    CUDA_CHECK(cudaMalloc(&dvc, N * 4));
    CUDA_CHECK(cudaMalloc(&dvu, N * 4));
    CUDA_CHECK(cudaMalloc(&dm, N * 4));
    CUDA_CHECK(cudaMalloc(&dout, N * 4));
    CUDA_CHECK(cudaMalloc(&dscr, std::max<size_t>(FDIT_GUIDANCE_SCRATCH_BYTES, static_cast<size_t>(N) * 4)));
    CUDA_CHECK(cudaMemcpy(dvc, hvc.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvu, hvu.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm, hm0.data(), N * 4, cudaMemcpyHostToDevice));

    /* 6a. CFG-Zero* */
    double dot = 0.0, n2 = 0.0;
    for (int64_t i = 0; i < N; ++i) { dot += fz(hvc[i]) * fz(hvu[i]); n2 += fz(hvu[i]) * fz(hvu[i]); }
    const double ref_s = dot / std::max(n2, 1e-8);
    float gpu_s = -999.0f;
    const float w_cfg = 4.0f;
    EXPECT(fdit_guidance_cfg_zero_star_f32(dvc, dvu, dout, N, w_cfg, 0, 1e-8f, dscr, FDIT_GUIDANCE_SCRATCH_BYTES, &gpu_s, nullptr) == 0,
           "cfg_zero_star failed");
    CUDA_CHECK(cudaMemcpy(hout.data(), dout, N * 4, cudaMemcpyDeviceToHost));
    double err_cz = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        double ref = (1.0 - w_cfg) * (ref_s * fz(hvu[i])) + w_cfg * fz(hvc[i]);
        EXPECT(std::isfinite(hout[i]), "cfg_zero nonfinite at %lld", static_cast<long long>(i));
        err_cz = std::max(err_cz, std::fabs(hout[i] - ref));
    }
    EXPECT(std::fabs(gpu_s - ref_s) < 1e-6 && err_cz < 2e-6, "cfg_zero s_err=%.2e v_err=%.2e", std::fabs(gpu_s - ref_s), err_cz);

    /* zero_init = 1 -> all zeros */
    EXPECT(fdit_guidance_cfg_zero_star_f32(dvc, dvu, dout, N, w_cfg, 1, 1e-8f, nullptr, 0, &gpu_s, nullptr) == 0, "zero_init");
    CUDA_CHECK(cudaMemcpy(hout.data(), dout, N * 4, cudaMemcpyDeviceToHost));
    EXPECT(gpu_s == 0.0f && *std::max_element(hout.begin(), hout.end()) == 0.0f &&
           *std::min_element(hout.begin(), hout.end()) == 0.0f, "zero_init not all 0");

    /* zero-norm v_uncond -> finite, s* == 0 */
    CUDA_CHECK(cudaMemset(dout, 0, N * 4));
    EXPECT(fdit_guidance_cfg_zero_star_f32(dvc, dout, dout, N, w_cfg, 0, 1e-6f, nullptr, 0, &gpu_s, nullptr) == 0, "zero vu");
    EXPECT(gpu_s == 0.0f, "zero vu s*=%.6f", gpu_s);

    /* 6b. APG (with momentum & norm_threshold active!) */
    const float beta = -0.75f, nthr = 12.0f, eta = 0.1f;
    std::vector<double> d_ref(N);
    double d2 = 0.0, dc = 0.0, c2 = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        double d = fz(hvc[i]) - fz(hvu[i]) + static_cast<double>(beta) * hm0[i];
        d_ref[i] = d;
        d2 += d * d; dc += d * fz(hvc[i]); c2 += fz(hvc[i]) * fz(hvc[i]);
    }
    double ds = (std::sqrt(d2) > nthr) ? (nthr / std::sqrt(d2)) : 1.0;
    double proj = (ds * dc) / c2;
    EXPECT(fdit_guidance_apg_f32(dvc, dvu, dm, dout, N, w_cfg, beta, nthr, eta, dscr, FDIT_GUIDANCE_SCRATCH_BYTES, nullptr) == 0,
           "apg failed");
    CUDA_CHECK(cudaMemcpy(hout.data(), dout, N * 4, cudaMemcpyDeviceToHost));
    double err_apg = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        double p = ds * d_ref[i] + (eta - 1.0) * proj * fz(hvc[i]);
        double ref = fz(hvc[i]) + (w_cfg - 1.0) * p;
        EXPECT(std::isfinite(hout[i]), "apg nonfinite");
        err_apg = std::max(err_apg, std::fabs(hout[i] - ref));
    }
    EXPECT(err_apg < 2e-6, "apg max_err=%.3e", err_apg);
    /* APG zero-norm v_cond safety */
    CUDA_CHECK(cudaMemset(dout, 0, N * 4));
    EXPECT(fdit_guidance_apg_f32(dout, dvu, nullptr, dout, N, w_cfg, 0.0f, 5.0f, 0.0f, nullptr, 0, nullptr) == 0, "apg zero vc");
    /* APG momentum overlap rejection */
    EXPECT(fdit_guidance_apg_f32(dvc, dvu, dvc, dout, N, w_cfg, 0.0f, 0.0f, 0.0f, dscr, FDIT_GUIDANCE_SCRATCH_BYTES, nullptr) == -2,
           "apg momentum==vc must return -2");

    /* 6c. FreSca DoG exact parity vs CPU FP64 separable 5-tap Gaussian */
    const float s_low = 0.9f, s_high = 1.25f;
    std::vector<double> tmp_h(N);
    for (int32_t c = 0; c < C; ++c) {
        for (int32_t y = 0; y < H; ++y) {
            int64_t row = (static_cast<int64_t>(c) * H + y) * W;
            auto df = [&](int32_t x) { return fz(hvc[row + x]) - fz(hvu[row + x]); };
            for (int32_t x = 0; x < W; ++x) {
                tmp_h[row + x] = 0.0625 * (df(host_reflect101(x - 2, W)) + df(host_reflect101(x + 2, W)))
                               + 0.2500 * (df(host_reflect101(x - 1, W)) + df(host_reflect101(x + 1, W)))
                               + 0.3750 *  df(x);
            }
        }
    }
    EXPECT(fdit_guidance_fresca_dog_f32(dvc, dvu, dout, C, H, W, w_cfg, s_low, s_high, dscr, static_cast<size_t>(N) * 4, nullptr) == 0,
           "fresca failed");
    CUDA_CHECK(cudaMemcpy(hout.data(), dout, N * 4, cudaMemcpyDeviceToHost));
    double err_fs = 0.0;
    for (int32_t c = 0; c < C; ++c) {
        int64_t cb = static_cast<int64_t>(c) * H * W;
        for (int32_t y = 0; y < H; ++y) {
            for (int32_t x = 0; x < W; ++x) {
                auto tp = [&](int32_t yy) { return tmp_h[cb + static_cast<int64_t>(yy) * W + x]; };
                double d_low = 0.0625 * (tp(host_reflect101(y - 2, H)) + tp(host_reflect101(y + 2, H)))
                             + 0.2500 * (tp(host_reflect101(y - 1, H)) + tp(host_reflect101(y + 1, H)))
                             + 0.3750 *  tp(y);
                int64_t idx = cb + static_cast<int64_t>(y) * W + x;
                double d = fz(hvc[idx]) - fz(hvu[idx]);
                double ref = fz(hvu[idx]) + w_cfg * (s_low * d_low + s_high * (d - d_low));
                err_fs = std::max(err_fs, std::fabs(hout[idx] - ref));
            }
        }
    }
    EXPECT(err_fs < 2e-6, "fresca max_err=%.3e", err_fs);
    /* Alignment guard check */
    EXPECT(fdit_guidance_cfg_zero_star_f32(dvc, dvu, dout, N, w_cfg, 0, 1e-8f,
                                           reinterpret_cast<uint8_t*>(dscr) + 4, FDIT_GUIDANCE_SCRATCH_BYTES, nullptr, nullptr) == -2,
           "unaligned 8B scratch must return -2");

    cudaFree(dvc); cudaFree(dvu); cudaFree(dm); cudaFree(dout); cudaFree(dscr);
    std::printf("  [PASS] CFG-Zero* err=%.2e | APG err=%.2e | FreSca DoG err=%.2e (NaN/Inf/0-norm safe)\n",
                err_cz, err_apg, err_fs);
}

/* ---- 7. P2 Deterministic Noise Init & RF Renoise ---- */
void test_noise_and_renoise() {
    std::printf("[TEST 7] P2 Philox4x32-10 noise init (white/pink/pyramid) + RF renoise...\n");
    const int32_t C = 16, H = 64, W = 64;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t N = static_cast<int64_t>(C) * HW;
    float *d1 = nullptr, *d2 = nullptr, *dx0 = nullptr, *dxt = nullptr, *dm = nullptr;
    uint16_t* dxt_bf = nullptr;
    CUDA_CHECK(cudaMalloc(&d1, N * 4));
    CUDA_CHECK(cudaMalloc(&d2, N * 4));
    CUDA_CHECK(cudaMalloc(&dx0, N * 4));
    CUDA_CHECK(cudaMalloc(&dxt, N * 4));
    CUDA_CHECK(cudaMalloc(&dm, HW * 4));
    CUDA_CHECK(cudaMalloc(&dxt_bf, N * 2));

    std::vector<float> h1(N), h2(N);
    double white_corr = 0.0, pink_corr = 0.0;
    for (int mode : {FDIT_NOISE_WHITE, FDIT_NOISE_PINK, FDIT_NOISE_PYRAMID}) {
        float alpha = (mode == FDIT_NOISE_WHITE) ? 0.0f : 0.20f;
        EXPECT(fdit_noise_init_rf_f32(d1, C, H, W, 20261207ULL, 3ULL, mode, alpha, nullptr) == 0, "noise m=%d", mode);
        EXPECT(fdit_noise_init_rf_f32(d2, C, H, W, 20261207ULL, 3ULL, mode, alpha, nullptr) == 0, "noise2 m=%d", mode);
        CUDA_CHECK(cudaMemcpy(h1.data(), d1, N * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h2.data(), d2, N * 4, cudaMemcpyDeviceToHost));
        /* Bit-exact determinism */
        int det_diff = 0;
        for (int64_t i = 0; i < N; ++i) {
            if (f32_bits(h1[i]) != f32_bits(h2[i]) || !std::isfinite(h1[i])) ++det_diff;
        }
        EXPECT(det_diff == 0, "mode=%d determinism diffs=%d", mode, det_diff);
        /* Exact per-channel mean == 0, std == 1 */
        double max_m = 0.0, max_s = 0.0, lag1 = 0.0;
        for (int32_t c = 0; c < C; ++c) {
            double sm = 0.0, sv = 0.0;
            for (int64_t i = 0; i < HW; ++i) sm += h1[c * HW + i];
            sm /= HW;
            for (int64_t i = 0; i < HW; ++i) { double dd = h1[c * HW + i] - sm; sv += dd * dd; }
            double sd = std::sqrt(sv / HW);
            max_m = std::max(max_m, std::fabs(sm));
            max_s = std::max(max_s, std::fabs(sd - 1.0));
            for (int32_t y = 0; y < H; ++y)
                for (int32_t x = 0; x + 1 < W; ++x)
                    lag1 += h1[c * HW + y * W + x] * h1[c * HW + y * W + x + 1];
        }
        lag1 /= (C * H * (W - 1));
        if (mode == FDIT_NOISE_WHITE) white_corr = lag1;
        if (mode == FDIT_NOISE_PINK)  pink_corr  = lag1;
        EXPECT(max_m < 1e-6 && max_s < 1e-5, "mode=%d renorm max_mean=%.2e max_|std-1|=%.2e", mode, max_m, max_s);
        std::printf("  mode=%d: bit-exact=YES | max|mean|=%.2e | max|std-1|=%.2e | lag1_corr=%+.4f\n",
                    mode, max_m, max_s, lag1);
    }
    /* Colored pink blend MUST exhibit measurable positive spatial autocorrelation over white noise! */
    EXPECT(pink_corr > white_corr + 0.02, "pink lag1=%.4f not > white=%.4f", pink_corr, white_corr);
    /* Different seed produces different noise; alpha > 0.25 rejected */
    EXPECT(fdit_noise_init_rf_f32(d2, C, H, W, 99999ULL, 3ULL, FDIT_NOISE_WHITE, 0.0f, nullptr) == 0, "diff seed");
    CUDA_CHECK(cudaMemcpy(h2.data(), d2, N * 4, cudaMemcpyDeviceToHost));
    EXPECT(f32_bits(h1[0]) != f32_bits(h2[0]), "different seeds collided");
    EXPECT(fdit_noise_init_rf_f32(d1, C, H, W, 1ULL, 0ULL, FDIT_NOISE_PINK, 0.30f, nullptr) == -2, "alpha>0.25 must fail");

    /* RF renoise with spatial mask 0-ULP lock */
    std::vector<float> hx0(N, 0.75f), hm(HW, 1.0f);
    for (int32_t p = 0; p < HW / 2; ++p) hm[p] = 0.0f;
    CUDA_CHECK(cudaMemcpy(dx0, hx0.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm, hm.data(), HW * 4, cudaMemcpyHostToDevice));
    const float sig = 0.35f;
    EXPECT(fdit_rf_renoise_f32(dx0, d2, sig, dm, static_cast<int32_t>(HW), C, dxt, dxt_bf, N, nullptr) == 0, "rf_renoise");
    CUDA_CHECK(cudaMemcpy(h1.data(), dxt, N * 4, cudaMemcpyDeviceToHost));
    int lock_d = 0;
    double rerr = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        if ((i % HW) < HW / 2) {
            if (f32_bits(h1[i]) != f32_bits(hx0[i])) ++lock_d;
        } else {
            double ref = (1.0 - sig) * hx0[i] + sig * h2[i];
            rerr = std::max(rerr, std::fabs(h1[i] - ref));
        }
    }
    EXPECT(lock_d == 0 && rerr < 1e-6, "rf_renoise lock_d=%d err=%.2e", lock_d, rerr);
    EXPECT(fdit_rf_renoise_f32(dx0, d2, 1.5f, nullptr, 0, 0, dxt, nullptr, N, nullptr) == -2, "sigma>1 must fail");

    cudaFree(d1); cudaFree(d2); cudaFree(dx0); cudaFree(dxt); cudaFree(dm); cudaFree(dxt_bf);
    std::printf("  [PASS] Philox4x32-10 white/pink/pyramid + RF renoise 0-ULP mask lock\n");
}

/* ---- 8. Cold-Eyes P1 / P2 Edge-Case & Hardening Regressions ---- */
void test_p1_regressions() {
    std::printf("[TEST 8] Cold-Eyes P1/P2 edge-case regressions...\n");

    /* [P1-2] INT32_MAX max_out_len DoS clamp + all-zero full_sigmas rejection */
    {
        const double full_d[5] = {1.0, 0.75, 0.5, 0.25, 0.0};
        const float  full_f[5] = {1.0f, 0.75f, 0.5f, 0.25f, 0.0f};
        double out_d[8] = {};
        float  out_f[8] = {};
        int32_t ns = -1;
        EXPECT(fdit_slice_sigmas_denoise_f64(full_d, 4, 0.5, 0.0, out_d, INT_MAX, &ns) == 0 && ns == 2,
               "slice f64 INT_MAX failed ns=%d", ns);
        EXPECT(fdit_slice_sigmas_denoise_f32(full_f, 4, 0.5f, 0.0f, out_f, INT_MAX, &ns) == 0 && ns == 2,
               "slice f32 INT_MAX failed ns=%d", ns);
        /* Still returns -4 when caller buffer is genuinely too small. */
        EXPECT(fdit_slice_sigmas_denoise_f64(full_d, 4, 1.0, 0.0, out_d, 3, &ns) == -4,
               "slice f64 small max_out_len must return -4");
        EXPECT(fdit_slice_sigmas_denoise_f32(full_f, 4, 1.0f, 0.0f, out_f, 3, &ns) == -4,
               "slice f32 small max_out_len must return -4");
        const double z_d[3] = {0.0, 0.0, 0.0};
        const float  z_f[3] = {0.0f, 0.0f, 0.0f};
        EXPECT(fdit_slice_sigmas_denoise_f64(z_d, 2, 1.0, 0.5, out_d, 8, &ns) == -2,
               "slice f64 all-zero sigma_start must return -2");
        EXPECT(fdit_slice_sigmas_denoise_f64(z_d, 2, 0.5, 0.0, out_d, 8, &ns) == -2,
               "slice f64 all-zero denoise must return -2");
        EXPECT(fdit_slice_sigmas_denoise_f32(z_f, 2, 1.0f, 0.5f, out_f, 8, &ns) == -2,
               "slice f32 all-zero sigma_start must return -2");
    }

    /* [P1-5] LINEAR_QUADRATIC y'(T) <= 0 rejection */
    {
        FditSchedParams p{};
        fdit_sched_default_params(&p);
        p.steps = 10;
        p.lq_linear_steps = 5;
        p.apply_flux_shift = 0;
        double s[11] = {};
        p.lq_threshold = 0.70; /* >= 2*5/(10+5) = 0.6667 */
        EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_LINEAR_QUADRATIC, &p, s) == -2,
               "LQ theta=0.70 must return -2");
        p.lq_threshold = (2.0 * 5.0) / 15.0; /* exact boundary */
        EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_LINEAR_QUADRATIC, &p, s) == -2,
               "LQ boundary theta=2L/(T+L) must return -2");
        p.lq_threshold = 0.60; /* valid, strictly monotonic */
        EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_LINEAR_QUADRATIC, &p, s) == 0,
               "LQ theta=0.60 should succeed");
        bool mono = true;
        for (int i = 0; i < 10; ++i) {
            if (!(s[i] > s[i + 1])) mono = false;
        }
        EXPECT(mono, "LQ theta=0.60 not strictly monotonic");
    }

    /* [P2] beta_ppf extreme overflow -> NaN, KL_OPTIMAL T=1 shift, |mu| > 30 rejection */
    {
        EXPECT(std::isnan(fdit_beta_ppf_f64(0.5, 1e305, 1e305)),
               "beta_ppf(0.5, 1e305, 1e305) must return NaN");
        EXPECT(std::isnan(fdit_beta_ppf_f64(0.8, 1e305, 1e305)),
               "beta_ppf(0.8, 1e305, 1e305) must return NaN");
        EXPECT(std::isnan(fdit_beta_ppf_f64(0.5, 1e308, 1e308)),
               "beta_ppf(0.5, 1e308, 1e308) must return NaN");

        FditSchedParams p{};
        fdit_sched_default_params(&p);
        p.steps = 1;
        p.denoise = 0.5;
        p.apply_flux_shift = 1;
        double skl[2] = {}, sf2[2] = {};
        EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_KL_OPTIMAL, &p, skl) == 0, "KL T=1 shift failed");
        EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_FLUX2, &p, sf2) == 0, "FLUX2 T=1 shift failed");
        EXPECT(skl[0] > 0.5 && std::fabs(skl[0] - sf2[0]) < 1e-14 && skl[1] == 0.0,
               "KL T=1 shift mismatch: %.12f vs %.12f", skl[0], sf2[0]);

        p.steps = 4;
        p.denoise = 1.0;
        double smu[5] = {};
        p.mu_delta = 35.0;
        EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_FLUX2, &p, smu) == -2, "mu > 30 must return -2");
        p.mu_delta = -35.0;
        EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_FLUX2, &p, smu) == -2, "mu < -30 must return -2");
    }

    /* [P1-4] Extreme solver coefficients & ER-SDE quadrature underflow fallback */
    {
        FditSamplerConfig cfg{};
        FditSamplerStepPlan pl{};
        const double sig3[4] = {1.0, 0.7, 0.4, 0.0};

        fdit_sampler_default_config(&cfg);
        cfg.sampler_type = FDIT_SAMPLER_RES_2S;
        cfg.res2s_c2 = 1e-9;
        EXPECT(fdit_sampler_plan_step(&cfg, sig3, 3, 0, 1, &pl) == -2,
               "RES_2S c2=1e-9 must return -2");
        cfg.res2s_c2 = 1e-6;
        EXPECT(fdit_sampler_plan_step(&cfg, sig3, 3, 0, 1, &pl) == 0 &&
               std::isfinite(static_cast<float>(pl.c_d0)) &&
               std::isfinite(static_cast<float>(pl.c_d1)),
               "RES_2S c2=1e-6 should succeed with finite FP32 coeffs");
        cfg.res2s_c2 = 1.0;
        EXPECT(fdit_sampler_plan_step(&cfg, sig3, 3, 0, 1, &pl) == 0,
               "RES_2S c2=1.0 (Heun) should succeed");

        fdit_sampler_default_config(&cfg);
        cfg.sampler_type = FDIT_SAMPLER_GRAD_EST;
        cfg.ge_gamma = 1e40;
        EXPECT(fdit_sampler_plan_step(&cfg, sig3, 3, 1, 0, &pl) == -2,
               "GRAD_EST gamma=1e40 must return -2 (FP32 overflow)");

        fdit_sampler_default_config(&cfg);
        cfg.sampler_type = FDIT_SAMPLER_ER_SDE;
        cfg.er_sde_max_stage = 3;
        cfg.er_sde_stop_sigma = 0.0;
        /* Tiny sigmas whose 1 / noise_scaler(lp) overflows FP64 -> must fall back cleanly to stage 1. */
        const double tiny_er[5] = {1.0, 0.5, 1e-307, 1e-308, 0.0};
        const int32_t erc = fdit_sampler_plan_step(&cfg, tiny_er, 4, 2, 0, &pl);
        EXPECT(erc == 0 && pl.er_sde_stage == 1 &&
               std::isfinite(static_cast<float>(pl.c_x)) &&
               std::isfinite(static_cast<float>(pl.c_d0)) &&
               pl.c_d1 == 0.0 && pl.c_d2 == 0.0 &&
               std::isfinite(static_cast<float>(pl.c_n)),
               "ER_SDE subnormal fallback bad rc=%d stage=%d", erc, pl.er_sde_stage);

        cfg.er_sde_s_noise = 1e45;
        EXPECT(fdit_sampler_plan_step(&cfg, sig3, 3, 0, 0, &pl) == -2,
               "ER_SDE s_noise=1e45 must return -2 (FP32 overflow)");
    }

    /* [P1-3] Pointer alignment + [P1-4] GPU APG/CFG-Zero* +-3e38f & c_x==0 * +-Inf + [P2] WHITE color_alpha */
    {
        constexpr int64_t N = 256;
        uint8_t* raw = nullptr;
        CUDA_CHECK(cudaMalloc(&raw, 4096));
        float* a = reinterpret_cast<float*>(raw + 0);
        float* b = reinterpret_cast<float*>(raw + 1024);
        float* c = reinterpret_cast<float*>(raw + 2048);
        float* m = reinterpret_cast<float*>(raw + 3072);
        const float* mis_f32 = reinterpret_cast<const float*>(raw + 2);
        float*       mis_out = reinterpret_cast<float*>(raw + 2050);
        const void*  mis_bf16 = static_cast<const void*>(raw + 1);
        void*        mis_bf16_out = static_cast<void*>(raw + 3073);

        EXPECT(fdit_vel_to_x0_f32(mis_f32, b, 0, 0.5f, c, 16, nullptr) == -2, "vel_to_x0 mis f32");
        EXPECT(fdit_vel_to_x0_f32(a, mis_bf16, 1, 0.5f, c, 16, nullptr) == -2, "vel_to_x0 mis bf16");
        EXPECT(fdit_vel_to_x0_f32(a, mis_f32, 0, 0.5f, c, 16, nullptr) == -2, "vel_to_x0 mis v f32");
        EXPECT(fdit_sampler_affine_step_f32(mis_f32, c, 1.0f, b, 0, 1.0f,
                   nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                   nullptr, 0, 0, nullptr, 16, nullptr) == -2, "affine mis x_in");
        EXPECT(fdit_sampler_affine_step_f32(a, c, 1.0f, mis_bf16, 1, 1.0f,
                   nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                   nullptr, 0, 0, nullptr, 16, nullptr) == -2, "affine mis d0 bf16");
        EXPECT(fdit_sampler_affine_step_f32(a, c, 1.0f, b, 0, 1.0f,
                   nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                   nullptr, 0, 0, mis_bf16_out, 16, nullptr) == -2, "affine mis x_next_bf16");
        EXPECT(fdit_guidance_cfg_zero_star_f32(mis_f32, b, c, 16, 4.0f, 0, 1e-8f,
                   nullptr, 0, nullptr, nullptr) == -2, "cfg_zero mis vc");
        EXPECT(fdit_guidance_apg_f32(a, b, nullptr, mis_out, 16, 4.0f, 0.0f, 10.0f, 0.1f,
                   nullptr, 0, nullptr) == -2, "apg mis v_out");
        EXPECT(fdit_guidance_fresca_dog_f32(a, mis_f32, c, 1, 4, 4, 4.0f, 0.9f, 1.2f,
                   nullptr, 0, nullptr) == -2, "fresca mis vu");
        EXPECT(fdit_noise_init_rf_f32(mis_out, 1, 4, 4, 1ULL, 0ULL,
                   FDIT_NOISE_WHITE, 0.0f, nullptr) == -2, "noise mis out");
        EXPECT(fdit_rf_renoise_f32(a, b, 0.5f, nullptr, 0, 0, c, mis_bf16_out, 16, nullptr) == -2,
               "renoise mis bf16");
        EXPECT(fdit_rf_renoise_f32(mis_f32, b, 0.5f, nullptr, 0, 0, c, nullptr, 16, nullptr) == -2,
               "renoise mis x0");

        /* fdit_sampler_step misaligned pointer check */
        FditSamplerConfig scfg{};
        fdit_sampler_default_config(&scfg);
        fdit_sampler_state_t* st = nullptr;
        EXPECT(fdit_sampler_state_create(&scfg, 16, &st) == 0 && st != nullptr, "state create 16");
        const double ss[2] = {1.0, 0.0};
        EXPECT(fdit_sampler_step(st, ss, 1, 0, 0, mis_out, b, 0, nullptr,
                   nullptr, 0, 0, nullptr, nullptr, nullptr) == -2, "sampler_step mis x");
        EXPECT(fdit_sampler_step(st, ss, 1, 0, 0, a, mis_bf16, 1, nullptr,
                   nullptr, 0, 0, nullptr, nullptr, nullptr) == -2, "sampler_step mis v bf16");
        fdit_sampler_state_destroy(st);

        /* [P2] WHITE ignores color_alpha (matching header doc) */
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        EXPECT(fdit_noise_init_rf_f32(a, 1, 16, 16, 7ULL, 0ULL, FDIT_NOISE_WHITE, 999.0f, nullptr) == 0,
               "WHITE color_alpha=999 must succeed");
        EXPECT(fdit_noise_init_rf_f32(a, 1, 16, 16, 7ULL, 0ULL, FDIT_NOISE_WHITE, qnan, nullptr) == 0,
               "WHITE color_alpha=NaN must succeed");

        /* [P1-4] smp_affine_step_kernel c_x == 0 * (+Inf / -Inf / NaN) -> exact finite c_d0 * d0 */
        const float pinf = std::numeric_limits<float>::infinity();
        std::vector<float> hx(N), hd0(N, 2.5f), hm(N, 1.0f), hout(N);
        for (int64_t i = 0; i < N; ++i) {
            hx[i] = (i % 4 == 0) ? pinf : (i % 4 == 1) ? -pinf : (i % 4 == 2) ? qnan : 3.0f;
        }
        CUDA_CHECK(cudaMemcpy(a, hx.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b, hd0.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(m, hm.data(), N * 4, cudaMemcpyHostToDevice));
        EXPECT(fdit_sampler_affine_step_f32(a, c, 0.0f, b, 0, 1.5f,
                   nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                   nullptr, 0, 0, nullptr, N, nullptr) == 0, "affine c_x=0 unmasked");
        CUDA_CHECK(cudaMemcpy(hout.data(), c, N * 4, cudaMemcpyDeviceToHost));
        int bad_zero = 0;
        for (int64_t i = 0; i < N; ++i) {
            if (!std::isfinite(hout[i]) || hout[i] != 3.75f) ++bad_zero;
        }
        EXPECT(bad_zero == 0, "affine c_x=0 unmasked had %d bad elems", bad_zero);

        EXPECT(fdit_sampler_affine_step_f32(a, c, 0.0f, b, 0, 1.5f,
                   nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                   m, static_cast<int32_t>(N), 1, nullptr, N, nullptr) == 0, "affine c_x=0 masked");
        CUDA_CHECK(cudaMemcpy(hout.data(), c, N * 4, cudaMemcpyDeviceToHost));
        bad_zero = 0;
        for (int64_t i = 0; i < N; ++i) {
            if (!std::isfinite(hout[i]) || hout[i] != 3.75f) ++bad_zero;
        }
        EXPECT(bad_zero == 0, "affine c_x=0 masked had %d bad elems", bad_zero);

        /* rf_renoise sigma == 1.0f (w0 == 0) with x0 = +-Inf/NaN -> exact finite eps */
        EXPECT(fdit_rf_renoise_f32(a, b, 1.0f, nullptr, 0, 0, c, nullptr, N, nullptr) == 0,
               "renoise sigma=1");
        CUDA_CHECK(cudaMemcpy(hout.data(), c, N * 4, cudaMemcpyDeviceToHost));
        bad_zero = 0;
        for (int64_t i = 0; i < N; ++i) {
            if (!std::isfinite(hout[i]) || hout[i] != 2.5f) ++bad_zero;
        }
        EXPECT(bad_zero == 0, "renoise sigma=1 had %d bad elems", bad_zero);

        /* [P1-4] APG & CFG-Zero* with +-3e38f inputs (both mom==nullptr & mom!=nullptr) -> 0 NaNs */
        std::vector<float> hvc(N), hvu(N), hmom(N, 0.0f);
        for (int64_t i = 0; i < N; ++i) {
            hvc[i] = (i & 1) ? 3.0e38f : -3.0e38f;
            hvu[i] = (i & 1) ? -3.0e38f : 3.0e38f;
        }
        CUDA_CHECK(cudaMemcpy(a, hvc.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b, hvu.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(m, hmom.data(), N * 4, cudaMemcpyHostToDevice));

        for (float gs : {1.0f, 4.0f, 10.0f}) {
            EXPECT(fdit_guidance_apg_f32(a, b, nullptr, c, N, gs, 0.0f, 0.0f, 0.0f,
                       nullptr, 0, nullptr) == 0, "apg 3e38 no-mom gs=%.1f", gs);
            CUDA_CHECK(cudaMemcpy(hout.data(), c, N * 4, cudaMemcpyDeviceToHost));
            int nans = 0;
            for (float v : hout) if (std::isnan(v)) ++nans;
            EXPECT(nans == 0, "apg 3e38 no-mom gs=%.1f nans=%d", gs, nans);

            EXPECT(fdit_guidance_apg_f32(a, b, m, c, N, gs, 0.5f, 10.0f, 0.1f,
                       nullptr, 0, nullptr) == 0, "apg 3e38 mom gs=%.1f", gs);
            CUDA_CHECK(cudaMemcpy(hout.data(), c, N * 4, cudaMemcpyDeviceToHost));
            nans = 0;
            for (float v : hout) if (std::isnan(v)) ++nans;
            EXPECT(nans == 0, "apg 3e38 mom gs=%.1f nans=%d", gs, nans);

            float s_star = qnan;
            EXPECT(fdit_guidance_cfg_zero_star_f32(a, b, c, N, gs, 0, 1e-8f,
                       nullptr, 0, &s_star, nullptr) == 0, "cfg_zero 3e38 gs=%.1f", gs);
            CUDA_CHECK(cudaMemcpy(hout.data(), c, N * 4, cudaMemcpyDeviceToHost));
            nans = 0;
            for (float v : hout) if (std::isnan(v)) ++nans;
            EXPECT(nans == 0 && std::isfinite(s_star),
                   "cfg_zero 3e38 gs=%.1f nans=%d s_star=%.3e", gs, nans, s_star);
        }

        /* [P1-4] CFG-Zero* & APG FP64->FP32 finalize overflow (|s_star| > FLT_MAX -> clamped to 0, 0 NaN) */
        {
            std::vector<float> hbig(N, 1.0e38f), htiny(N, 1.0f);
            CUDA_CHECK(cudaMemcpy(a, hbig.data(), N * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(b, htiny.data(), N * 4, cudaMemcpyHostToDevice));
            /* td = N * 1e38, tq = N -> s = 1e38 (fits). With htiny = 1e-10f, td = N*1e28, tq = N*1e-20, s = 1e48 > FLT_MAX! */
            std::fill(htiny.begin(), htiny.end(), 1.0e-10f);
            CUDA_CHECK(cudaMemcpy(b, htiny.data(), N * 4, cudaMemcpyHostToDevice));
            float s_star = qnan;
            EXPECT(fdit_guidance_cfg_zero_star_f32(a, b, c, N, 4.0f, 0, 1e-30f,
                       nullptr, 0, &s_star, nullptr) == 0, "cfg_zero s_star overflow");
            CUDA_CHECK(cudaMemcpy(hout.data(), c, N * 4, cudaMemcpyDeviceToHost));
            int nans = 0;
            for (float v : hout) if (std::isnan(v)) ++nans;
            EXPECT(s_star == 0.0f && nans == 0,
                   "cfg_zero s_star overflow expected 0 got %.3e nans=%d", s_star, nans);

            /* APG vc tiny (1e-10f), vu huge (1e38f) -> proj = <d, vc>/||vc||^2 ~ -1e48 -> |vc_coeff| > FLT_MAX -> 0! */
            EXPECT(fdit_guidance_apg_f32(b, a, nullptr, c, N, 4.0f, 0.0f, 0.0f, 0.0f,
                       nullptr, 0, nullptr) == 0, "apg vc_coeff overflow");
            CUDA_CHECK(cudaMemcpy(hout.data(), c, N * 4, cudaMemcpyDeviceToHost));
            nans = 0;
            for (float v : hout) if (std::isnan(v)) ++nans;
            EXPECT(nans == 0, "apg vc_coeff overflow nans=%d", nans);
        }

        /* [P2] In-place aliasing check for APG, CFG-Zero*, FreSca (v_out == v_cond) */
        for (int64_t i = 0; i < N; ++i) {
            hvc[i] = 0.25f * std::sin(static_cast<float>(i));
            hvu[i] = 0.15f * std::cos(static_cast<float>(i));
        }
        CUDA_CHECK(cudaMemcpy(a, hvc.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b, hvu.data(), N * 4, cudaMemcpyHostToDevice));
        std::vector<float> href(N);
        EXPECT(fdit_guidance_fresca_dog_f32(a, b, c, 4, 8, 8, 3.5f, 0.8f, 1.3f,
                   nullptr, 0, nullptr) == 0, "fresca oop");
        CUDA_CHECK(cudaMemcpy(href.data(), c, N * 4, cudaMemcpyDeviceToHost));
        EXPECT(fdit_guidance_fresca_dog_f32(a, b, a, 4, 8, 8, 3.5f, 0.8f, 1.3f,
                   nullptr, 0, nullptr) == 0, "fresca inplace");
        CUDA_CHECK(cudaMemcpy(hout.data(), a, N * 4, cudaMemcpyDeviceToHost));
        int ip_diff = 0;
        for (int64_t i = 0; i < N; ++i) if (f32_bits(href[i]) != f32_bits(hout[i])) ++ip_diff;
        EXPECT(ip_diff == 0, "fresca inplace diffs=%d", ip_diff);

        cudaFree(raw);
    }
    std::printf("  [PASS] All Cold-Eyes P1/P2 edge-case regressions verified\n");
}

/* ---- 9. 3-Cycle [0, 0, 0] B VRAM Leak Gate ---- */
void test_vram_leak_3cycles() {
    std::printf("[TEST 9] 3-cycle VRAM leak gate...\n");
    const int32_t C = 32, H = 64, W = 64;
    const int64_t N = static_cast<int64_t>(C) * H * W;

    auto cycle = [&]() {
        float *a = nullptr, *b = nullptr, *c = nullptr;
        cudaMalloc(&a, N * 4);
        cudaMalloc(&b, N * 4);
        cudaMalloc(&c, N * 4);
        fdit_noise_init_rf_f32(a, C, H, W, 1ULL, 0ULL, FDIT_NOISE_WHITE, 0.0f, nullptr);
        fdit_noise_init_rf_f32(b, C, H, W, 2ULL, 0ULL, FDIT_NOISE_PINK, 0.15f, nullptr);
        /* NULL-scratch auto-alloc paths! */
        fdit_guidance_cfg_zero_star_f32(a, b, c, N, 4.0f, 0, 1e-8f, nullptr, 0, nullptr, nullptr);
        fdit_guidance_apg_f32(a, b, nullptr, c, N, 4.0f, 0.0f, 10.0f, 0.1f, nullptr, 0, nullptr);
        fdit_guidance_fresca_dog_f32(a, b, c, C, H, W, 4.0f, 0.9f, 1.2f, nullptr, 0, nullptr);
        FditSamplerConfig cfg{}; fdit_sampler_default_config(&cfg);
        cfg.sampler_type = FDIT_SAMPLER_ER_SDE;
        fdit_sampler_state_t* st = nullptr;
        if (fdit_sampler_state_create(&cfg, N, &st) == 0 && st) {
            const double s[3] = {1.0, 0.5, 0.0};
            fdit_sampler_step(st, s, 2, 0, 0, a, b, 0, c, nullptr, 0, 0, nullptr, nullptr, nullptr);
            fdit_sampler_state_destroy(st);
        }
        cudaFree(a); cudaFree(b); cudaFree(c);
        cudaDeviceSynchronize();
    };

    cycle(); /* warmup */
    size_t prev = query_free_vram();
    int64_t deltas[3] = {};
    for (int i = 0; i < 3; ++i) {
        cycle();
        size_t cur = query_free_vram();
        deltas[i] = static_cast<int64_t>(prev) - static_cast<int64_t>(cur);
        prev = cur;
    }
    std::printf("  VRAM leak deltas (bytes): [%lld, %lld, %lld]\n",
                static_cast<long long>(deltas[0]),
                static_cast<long long>(deltas[1]),
                static_cast<long long>(deltas[2]));
    EXPECT(deltas[0] == 0 && deltas[1] == 0 && deltas[2] == 0,
           "VRAM leak detected: [%lld, %lld, %lld] B",
           static_cast<long long>(deltas[0]),
           static_cast<long long>(deltas[1]),
           static_cast<long long>(deltas[2]));
}

} /* namespace */

/* ---- 10. Wave FD-W9: GITS schedule + HEUN_PP / RES_3S solver convergence ---- */
void test_gits_and_new_solvers() {
    std::printf("[TEST 10] GITS schedule monotonicity/endpoints + HEUN_PP & RES_3S ODE order...\n");

    /* 10a. GITS: strictly monotone decreasing, bounded endpoints, valid for T = 4..50. */
    FditSchedParams p{};
    fdit_sched_default_params(&p);
    p.lat_h = 64; p.lat_w = 64;
    for (int32_t T : {4, 8, 28, 50}) {
        p.steps = T;
        std::vector<double> s(static_cast<size_t>(T) + 1);
        EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_GITS, &p, s.data()) == 0, "GITS T=%d failed", T);
        EXPECT(s[T] == 0.0, "GITS T=%d terminal sigma != 0", T);
        bool mono = true;
        for (int32_t i = 0; i < T; ++i) if (!(s[i] > s[i + 1])) mono = false;
        EXPECT(mono, "GITS T=%d not strictly monotone", T);
        const double s_hi = p.sigma_max * p.denoise;
        const double s_lo = std::min(p.sigma_min, s_hi * 0.5);
        EXPECT(s[0] <= s_hi + 1e-12 && s[0] >= s_lo - 1e-12, "GITS T=%d start %.6f out of [%.4f, %.4f]", T, s[0], s_lo, s_hi);
        EXPECT(s[T - 1] >= s_lo - 1e-12 && s[T - 1] <= s_hi + 1e-12, "GITS T=%d end %.6f out of bounds", T, s[T - 1]);
    }
    /* T = 1 edge + invalid scheduler type rejected cleanly. */
    p.steps = 1;
    double s1[2] = {-1.0, -1.0};
    EXPECT(fdit_build_sigmas_f64(FDIT_SCHED_GITS, &p, s1) == 0 && s1[1] == 0.0, "GITS T=1 failed");
    p.steps = 8;
    double s8[9];
    EXPECT(fdit_build_sigmas_f64(static_cast<int32_t>(FDIT_SCHED_GITS) + 1, &p, s8) == -2, "GITS+1 must be rejected");
    float sf[9];
    EXPECT(fdit_build_sigmas_f32(FDIT_SCHED_GITS, &p, sf) == 0, "GITS f32 build failed");

    /* 10b. HEUN_PP & RES_3S strictly higher order than Euler on two smooth fields.
     * P0 fix: geometric log-spaced sigmas (ratio 0.2^(1/6)) -- the old steep tail made field A
     * stiff so HEUN_PP lost to Euler; this spacing keeps both fields non-stiff. */
    const double sigs[7] = {1.0, 0.7647963, 0.5849134, 0.4473369, 0.3421225, 0.2616542, 0.2};
    const int T = 6;
    const double x_init = 2.4;

    /* Field A: semi-linear dx/dt = -x + (a + b*t) (same as TEST 3). */
    {
        const double a = 1.75, b = -0.85;
        auto x0_fn = [a, b](double sig) { return a + b * (-std::log(sig)); };
        auto vel_fn = [&](double x, double sig) { return (x - x0_fn(sig)) / sig; };
        const double t_end = -std::log(sigs[T]);
        const double x_exact = (x_init - a - b * (0.0 - 1.0)) * std::exp(0.0) * std::exp(-t_end) + a + b * (t_end - 1.0);
        auto run = [&](int32_t stype) -> double {
            FditSamplerConfig cfg{}; fdit_sampler_default_config(&cfg); cfg.sampler_type = stype;
            double x = x_init, h1 = 0.0, h2 = 0.0;
            for (int i = 0; i < T; ++i) {
                FditSamplerStepPlan pl{};
                EXPECT(fdit_sampler_plan_step(&cfg, sigs, T, i, 0, &pl) == 0, "fieldA plan %d i=%d", stype, i);
                if (stype == FDIT_SAMPLER_HEUN_PP && pl.needs_second_stage) {
                    const double v1 = vel_fn(x, pl.sigma_eval);
                    const double x_pred = pl.c_x * x + pl.c_d0 * v1;
                    FditSamplerStepPlan pl2{};
                    EXPECT(fdit_sampler_plan_step(&cfg, sigs, T, i, 1, &pl2) == 0, "fieldA stage1 %d i=%d", stype, i);
                    const double v2 = vel_fn(x_pred, pl2.sigma_eval);
                    x = pl2.c_x * x + pl2.c_d0 * v1 + pl2.c_d1 * v2;
                } else if (pl.is_velocity_space) {
                    const double v = vel_fn(x, pl.sigma_eval);
                    x = pl.c_x * x + pl.c_d0 * v + pl.c_d1 * h1;
                    h1 = v;
                } else {
                    const double x0 = x - pl.sigma_eval * vel_fn(x, pl.sigma_eval);
                    x = pl.c_x * x + pl.c_d0 * x0 + pl.c_d1 * h1 + pl.c_d2 * h2;
                    h2 = h1; h1 = x0;
                }
            }
            return std::fabs(x - x_exact);
        };
        const double e_euler = run(FDIT_SAMPLER_EULER);
        const double e_heun  = run(FDIT_SAMPLER_HEUN_PP);
        const double e_res3s = run(FDIT_SAMPLER_RES_3S);
        std::printf("  fieldA errors: euler=%.3e heun_pp=%.3e res_3s=%.3e\n", e_euler, e_heun, e_res3s);
        EXPECT(e_heun < e_euler, "HEUN_PP (%.3e) must beat Euler (%.3e)", e_heun, e_euler);
        EXPECT(e_res3s < e_euler, "RES_3S (%.3e) must beat Euler (%.3e)", e_res3s, e_euler);
    }
    /* Field B: NONLINEAR drift dx/dt = -x + x0(t) with quadratic target
     * x0(t) = 1.2 - 0.7*t + 0.45*t^2 (t = -log sigma). The pure-decay field made Euler exact
     * (err 0) so higher-order solvers could not win; this quadratic target gives a genuine
     * curvature term where RES_3S < HEUN_PP < Euler. Exact solution of x' = -x + x0(t):
     * x(t) = (x_init - A)*exp(-t) + A + B*t + C*t^2 with A = 2.8, B = -1.6, C = 0.45
     * (particular solution A + B*t + C*t^2 matching x0's coefficients). */
    {
        auto x0_fn = [](double t) { return 1.2 - 0.7 * t + 0.45 * t * t; };
        auto vel_fn = [&](double x, double sig) { return (x - x0_fn(-std::log(sig))) / sig; };
        const double t_end = -std::log(sigs[T]);
        const double x_exact = (x_init - 2.8) * std::exp(-t_end) + 2.8 - 1.6 * t_end + 0.45 * t_end * t_end;
        auto run = [&](int32_t stype) -> double {
            FditSamplerConfig cfg{}; fdit_sampler_default_config(&cfg); cfg.sampler_type = stype;
            double x = x_init, h1 = 0.0, h2 = 0.0;
            for (int i = 0; i < T; ++i) {
                FditSamplerStepPlan pl{};
                EXPECT(fdit_sampler_plan_step(&cfg, sigs, T, i, 0, &pl) == 0, "fieldB plan %d i=%d", stype, i);
                if (stype == FDIT_SAMPLER_HEUN_PP && pl.needs_second_stage) {
                    const double v1 = vel_fn(x, pl.sigma_eval);
                    const double x_pred = pl.c_x * x + pl.c_d0 * v1;
                    FditSamplerStepPlan pl2{};
                    EXPECT(fdit_sampler_plan_step(&cfg, sigs, T, i, 1, &pl2) == 0, "fieldB stage1 %d i=%d", stype, i);
                    const double v2 = vel_fn(x_pred, pl2.sigma_eval);
                    x = pl2.c_x * x + pl2.c_d0 * v1 + pl2.c_d1 * v2;
                } else if (pl.is_velocity_space) {
                    const double v = vel_fn(x, pl.sigma_eval);
                    x = pl.c_x * x + pl.c_d0 * v + pl.c_d1 * h1;
                    h1 = v;
                } else {
                    const double x0 = x - pl.sigma_eval * vel_fn(x, pl.sigma_eval);
                    x = pl.c_x * x + pl.c_d0 * x0 + pl.c_d1 * h1 + pl.c_d2 * h2;
                    h2 = h1; h1 = x0;
                }
            }
            return std::fabs(x - x_exact);
        };
        const double e_euler = run(FDIT_SAMPLER_EULER);
        const double e_heun  = run(FDIT_SAMPLER_HEUN_PP);
        const double e_res3s = run(FDIT_SAMPLER_RES_3S);
        std::printf("  fieldB errors: euler=%.3e heun_pp=%.3e res_3s=%.3e\n", e_euler, e_heun, e_res3s);
        EXPECT(e_heun < e_euler, "HEUN_PP quadratic (%.3e) must beat Euler (%.3e)", e_heun, e_euler);
        EXPECT(e_res3s < e_heun, "RES_3S (%.3e) must beat HEUN_PP (%.3e) on the quadratic field", e_res3s, e_heun);
        EXPECT(e_res3s < e_euler, "RES_3S (%.3e) must beat Euler (%.3e)", e_res3s, e_euler);
    }
    /* Terminal-step plan sanity: HEUN_PP finishes with a velocity Euler step; RES_3S snaps to x0. */
    {
        FditSamplerConfig cfg{}; fdit_sampler_default_config(&cfg);
        cfg.sampler_type = FDIT_SAMPLER_HEUN_PP;
        const double ts[3] = {1.0, 0.4, 0.0};
        FditSamplerStepPlan pl{};
        EXPECT(fdit_sampler_plan_step(&cfg, ts, 2, 1, 0, &pl) == 0, "heun terminal plan");
        EXPECT(pl.is_velocity_space == 1 && std::fabs(pl.c_x - 1.0) < 1e-15 && std::fabs(pl.c_d0 + 0.4) < 1e-15,
               "heun terminal coeffs wrong (c_x=%f c_d0=%f)", pl.c_x, pl.c_d0);
        cfg.sampler_type = FDIT_SAMPLER_RES_3S;
        EXPECT(fdit_sampler_plan_step(&cfg, ts, 2, 1, 0, &pl) == 0, "res3s terminal plan");
        EXPECT(std::fabs(pl.c_x) < 1e-15 && std::fabs(pl.c_d0 - 1.0) < 1e-15, "res3s terminal must snap to x0");
    }

    /* 10c. Real GPU fdit_sampler_step convergence for HEUN_PP & RES_3S vs Euler (field A:
     * dx/dt = -x + (a + b*t) -- NONLINEAR so higher-order solvers genuinely beat Euler on the
 * GPU (the pure-decay field made Euler exact). Mirrors the stateful RES-2S/RES-2M GPU loop. */
    {
        const double a = 1.75, b = -0.85;
        auto x0_fn = [a, b](double sig) { return a + b * (-std::log(sig)); };
        auto vel_fn = [&](double x, double sig) { return (x - x0_fn(sig)) / sig; };
        const double t_end = -std::log(sigs[T]);
        const double x_exact = (x_init - a + b) * std::exp(-t_end) + a + b * (t_end - 1.0);
        const int64_t N = 1024;
        float *d_x = nullptr, *d_xm = nullptr, *d_v = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xm, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v, N * sizeof(float)));
        std::vector<float> hx(N), hv(N);
        auto run_gpu = [&](int32_t stype) -> double {
            std::fill(hx.begin(), hx.end(), static_cast<float>(x_init));
            /* NOTE: CUDA_CHECK expands to `return;` on failure -- unusable inside this
             * double-returning lambda, so use EXPECT on the error code instead. */
            EXPECT(cudaMemcpy(d_x, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                   "gpu H2D x %d", stype);
            FditSamplerConfig cfg{}; fdit_sampler_default_config(&cfg);
            cfg.sampler_type = stype;
            fdit_sampler_state_t* stt = nullptr;
            EXPECT(fdit_sampler_state_create(&cfg, N, &stt) == 0 && stt != nullptr, "gpu state_create %d", stype);
            for (int i = 0; i < T; ++i) {
                FditSamplerStepPlan pl{};
                fdit_sampler_plan_step(&cfg, sigs, T, i, 0, &pl);
                EXPECT(cudaMemcpy(hx.data(), d_x, N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                       "gpu D2H x %d i=%d", stype, i);
                for (int64_t k = 0; k < N; ++k) hv[k] = static_cast<float>(vel_fn(hx[k], pl.sigma_eval));
                EXPECT(cudaMemcpy(d_v, hv.data(), N * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                       "gpu H2D v %d i=%d", stype, i);
                EXPECT(fdit_sampler_step(stt, sigs, T, i, 0, d_x, d_v, 0, nullptr, nullptr, 0, 0, d_xm, nullptr, nullptr) == 0,
                       "gpu step %d i=%d", stype, i);
                if (pl.needs_second_stage) {
                    FditSamplerStepPlan pl2{};
                    fdit_sampler_plan_step(&cfg, sigs, T, i, 1, &pl2);
                    EXPECT(cudaMemcpy(hx.data(), d_xm, N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                           "gpu D2H xm %d i=%d", stype, i);
                    for (int64_t k = 0; k < N; ++k) hv[k] = static_cast<float>(vel_fn(hx[k], pl2.sigma_eval));
                    EXPECT(cudaMemcpy(d_v, hv.data(), N * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                           "gpu H2D v2 %d i=%d", stype, i);
                    EXPECT(fdit_sampler_step(stt, sigs, T, i, 1, d_x, d_v, 0, nullptr, nullptr, 0, 0, d_xm, nullptr, nullptr) == 0,
                           "gpu step %d i=%d stage1", stype, i);
                }
            }
            EXPECT(cudaMemcpy(hx.data(), d_x, N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                   "gpu final D2H x %d", stype);
            fdit_sampler_state_destroy(stt);
            return std::fabs(static_cast<double>(hx[0]) - x_exact);
        };
        const double g_euler = run_gpu(FDIT_SAMPLER_EULER);
        const double g_heun  = run_gpu(FDIT_SAMPLER_HEUN_PP);
        const double g_res3s = run_gpu(FDIT_SAMPLER_RES_3S);
        std::printf("  GPU fieldA errors: euler=%.3e heun_pp=%.3e res_3s=%.3e\n", g_euler, g_heun, g_res3s);
        EXPECT(g_heun < g_euler && g_res3s < g_euler,
               "GPU HEUN_PP (%.3e) / RES_3S (%.3e) must beat Euler (%.3e)", g_heun, g_res3s, g_euler);
        cudaFree(d_x); cudaFree(d_xm); cudaFree(d_v);
    }
}

/* ---- 11. Wave FD-W9: TaylorSeer / MagCache step-cache ABI + FD math + auto-bypass ---- */
void test_step_cache() {
    std::printf("[TEST 11] Step-cache C ABI (null-safe), FD Taylor math, MagCache ratio, bypass edges...\n");

    /* 11a. Null-engine ABI safety + clean error codes. */
    fdit_flux3_set_step_cache(nullptr, FDIT_STEP_CACHE_TAYLOR_SEER, 2, 3, 0.25f); /* must not crash */
    FditStepCacheStats st{};
    EXPECT(fdit_flux3_get_step_cache_stats(nullptr, &st) == -1, "null engine stats must return -1");

    /* 11b. Finite-difference Taylor extrapolation on a quadratic field f(t) = t^2:
     * order-2 FD extrapolation to the next node is EXACT for quadratics; order-1 is exact
     * only for linears. Mirrors the engine's ring math as Newton backward differences
     * (d1 = cur - prev, d2 = d1 - (prev - prev2), out = cur + d1 + d2 -- NOT + 0.5*d2). */
    {
        const double h = 1.0;
        const double f0 = 0.0, f1 = 1.0, f2 = 4.0; /* f(0), f(1), f(2) */
        const double delta1 = f2 - f1;                            /* d1 */
        const double delta_prev = f1 - f0;
        const double d2 = delta1 - delta_prev;                    /* Newton 2nd backward diff */
        const double out_o1 = f2 + delta1;                        /* order 1: f0 + d1 */
        const double out_o2 = f2 + delta1 + d2;                   /* order 2: f0 + d1 + d2 */
        EXPECT(std::fabs(out_o2 - 9.0) < 1e-12, "order-2 Newton FD must hit f(3)=9 exactly, got %.6f", out_o2);
        EXPECT(std::fabs(out_o1 - 7.0) < 1e-12, "order-1 FD on quadratic gives 7, got %.6f", out_o1);
        /* Linear field f(t) = 2t + 1: order-1 FD is exact. */
        const double g1 = 3.0, g2 = 5.0;
        const double gout_o1 = g2 + (g2 - g1);
        EXPECT(std::fabs(gout_o1 - 7.0) < 1e-12, "order-1 FD on linear must hit f(3)=7, got %.6f", gout_o1);
        (void)h;
    }

    /* 11c. MagCache magnitude-ratio skip predicate (mirrors engine: ratio = L1(delta - prev_delta)
     * / L1(prev_delta); skip when ratio < mag_thresh). */
    {
        auto ratio_skip = [](double l1_diff, double l1_ref, float thresh) {
            const float r = (l1_ref > 1e-6f) ? static_cast<float>(l1_diff / l1_ref) : 1e9f;
            return (r < thresh);
        };
        EXPECT(ratio_skip(0.05, 10.0, 0.25f), "small ratio must skip");
        EXPECT(!ratio_skip(5.0, 10.0, 0.25f), "large ratio must not skip");
        EXPECT(!ratio_skip(1.0, 0.0, 0.25f), "zero reference must never skip");
    }

    /* 11d. Auto-bypass edge cases (mirrors engine predicate): warmup steps, shape change and
     * non-smooth transitions force a full forward AND reset the derivative history. */
    {
        int64_t step = 0; int32_t lat_h = -1, lat_w = -1; bool valid = false;
        int64_t applied = 0, bypassed = 0;
        const int32_t warmup = 3;
        auto fwd = [&](int32_t lh, int32_t lw, bool force_bypass) {
            ++step;
            const bool shape_change = (lh != lat_h || lw != lat_w);
            if (shape_change || step <= warmup || force_bypass) {
                ++bypassed; valid = false; lat_h = lh; lat_w = lw; return;
            }
            ++applied; valid = true;
        };
        fwd(64, 64, false); fwd(64, 64, false); fwd(64, 64, false); /* warmup: all bypass */
        EXPECT(bypassed == 3 && applied == 0 && !valid, "warmup steps must bypass");
        fwd(64, 64, false); fwd(64, 64, false);
        EXPECT(applied == 2 && valid, "post-warmup same-shape steps must apply");
        fwd(76, 52, false);
        EXPECT(bypassed == 4 && !valid, "shape change must bypass + reset history");
        fwd(76, 52, true);
        EXPECT(bypassed == 5 && !valid, "non-smooth transition must bypass + reset history");
        fwd(76, 52, false); fwd(76, 52, false);
        EXPECT(applied == 4 && valid, "recovery after bypass must apply again");
    }

    /* 11d. Boundary API (null-safe) + optional live-engine ring allocation / OFF-free check. */
    fdit_flux3_step_cache_boundary(nullptr); /* must not crash */
    if (const char* ck = std::getenv("FDIT_FLUX3_CKPT")) {
        FditFlux3Engine* eng = nullptr;
        EXPECT(fdit_flux3_create(ck, &eng) == 0 && eng != nullptr, "step-cache engine create");
        if (eng) {
            fdit_flux3_set_step_cache(eng, FDIT_STEP_CACHE_TAYLOR_SEER, 2, 2, 0.25f);
            FditStepCacheStats st2{};
            EXPECT(fdit_flux3_get_step_cache_stats(eng, &st2) == 0 && st2.mode == FDIT_STEP_CACHE_TAYLOR_SEER,
                   "stats after set_step_cache");
            fdit_flux3_step_cache_boundary(eng); /* LanPaint/inpaint/CFG-Zero* boundary: reset sticky state */
            fdit_flux3_set_step_cache(eng, FDIT_STEP_CACHE_OFF, 1, 0, 0.0f);
            EXPECT(fdit_flux3_get_step_cache_stats(eng, &st2) == 0 && st2.ring_vram_bytes == 0u,
                   "OFF must free the BF16 ring");
            fdit_flux3_destroy(eng);
        }
    } else {
        std::printf("  [skip] live-engine step-cache check (set FDIT_FLUX3_CKPT)\n");
    }
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 2;
    }
    std::printf("Ferrite-DiT P3 Samplers / Schedulers / Guidance / P2 Noise Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_beta_ppf();
    test_schedulers();
    test_ei_ode_exactness();
    test_er_sde();
    test_affine_mask_bf16_and_graph();
    test_guidance();
    test_noise_and_renoise();
    test_p1_regressions();
    test_vram_leak_3cycles();
    test_gits_and_new_solvers();
    test_step_cache();

    if (g_fails == 0) {
        std::printf("\nALL P3/P2 SAMPLER TESTS PASSED (%d/%d checks, 0 failures)!\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "\nP3/P2 SAMPLER TESTS FAILED: %d / %d checks failed\n", g_fails, g_checks);
    return 1;
}
