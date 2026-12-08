#ifndef FERRITE_DIT_SAMPLERS_H
#define FERRITE_DIT_SAMPLERS_H

/*
 * Ferrite-DiT Wave 1 / Phase S2-b — Unified Flow-Matching Samplers, Schedulers,
 * Training-Free Guidance Operators (CFG-Zero*, APG, FreSca DoG) & P2 Noise / RF Cascade Helpers.
 *
 * Portable C11 / C++17 header compatible with MSVC (/W4, DLL import/export), GCC, and Clang.
 * Guarantees:
 *   - 0 B extra weight VRAM; deterministic execution (zero atomicAdd, Philox4x32-10 RNG).
 *   - CUDA-Graph capture-safe GPU kernels (zero allocations when scratch is supplied / unused).
 *   - NaN / +/-Inf safe, wrap-free pointer overlap checks, strict 0-ULP mask==0 pixel lock.
 */
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#ifndef FDIT_API
  #ifdef _WIN32
    #ifdef FERRITE_DIT_BUILD_DLL
      #define FDIT_API __declspec(dllexport)
    #else
      #define FDIT_API __declspec(dllimport)
    #endif
  #else
    #define FDIT_API __attribute__((visibility("default")))
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed scratch size (bytes) sufficient for zero-alloc CUDA-Graph capture of
 * fdit_guidance_cfg_zero_star_f32 and fdit_guidance_apg_f32 (256 CTAs x 3 FP64 + header). */
#define FDIT_GUIDANCE_SCRATCH_BYTES 8192u

typedef enum FditSamplerType {
    FDIT_SAMPLER_EULER    = 0, /* 1 NFE/step — 1st-order ODE (default for distilled Klein) */
    FDIT_SAMPLER_RES_2M   = 1, /* 1 NFE/step — 2nd-order multistep EI (arXiv:2308.02157) */
    FDIT_SAMPLER_RES_2S   = 2, /* 2 NFE/step (2T-1) — 2nd-order explicit RK-EI (c2=0.5) */
    FDIT_SAMPLER_ER_SDE   = 3, /* 1 NFE/step — 3rd-order CONST RF ER-SDE (arXiv:2309.06169) */
    FDIT_SAMPLER_GRAD_EST = 4, /* 1 NFE/step — Gradient Estimation (arXiv:2306.04848) */
    FDIT_SAMPLER_DPMPP_2M = 5, /* 1 NFE/step — DPM-Solver++(2M) parity baseline (arXiv:2211.01095) */
    FDIT_SAMPLER_HEUN_PP  = 6, /* 2 NFE/step — Heun++ 2nd-order predictor-corrector (velocity space) */
    FDIT_SAMPLER_RES_3S   = 7  /* 1 NFE/step — RES4LYF 3rd-order exponential integrator res_3s */
} FditSamplerType;

typedef enum FditSchedulerType {
    FDIT_SCHED_FLUX2            = 0, /* BFL empirical mu shift + optional mu_delta */
    FDIT_SCHED_BETA57           = 1, /* Beta(0.5, 0.7) PPF + flux2 shift */
    FDIT_SCHED_BETA             = 2, /* Generalized Beta(alpha, beta) PPF + flux2 shift */
    FDIT_SCHED_BONG_TANGENT     = 3, /* 1- or 2-stage normalized atan S-curve (RES4LYF) */
    FDIT_SCHED_LINEAR_QUADRATIC = 4, /* Genmo Mochi / ComfyUI C1 linear + quadratic */
    FDIT_SCHED_KL_OPTIMAL       = 5, /* tan/atan KL-optimal schedule */
    FDIT_SCHED_GITS             = 6  /* optimal GITS geometric log-space schedule (4..50 steps) */
} FditSchedulerType;

typedef enum FditNoiseColorMode {
    FDIT_NOISE_WHITE   = 0, /* Unbiased isotropic standard normal N(0, 1) */
    FDIT_NOISE_PINK    = 1, /* 1/f 3-octave multi-scale blend (re-normalized mean=0, std=1) */
    FDIT_NOISE_PYRAMID = 2  /* Pyramid 3-octave blend (re-normalized mean=0, std=1) */
} FditNoiseColorMode;

typedef struct FditSchedParams {
    int32_t steps;             /* >= 1, <= 4096 (writes steps + 1 sigmas ending in 0.0) */
    int32_t lat_h;             /* latent height (seq = lat_h * lat_w for empirical mu) */
    int32_t lat_w;             /* latent width */
    int32_t apply_flux_shift;  /* -1 = auto (1 for FLUX2/BETA57/BETA, 0 otherwise), 0 = off, 1 = on */
    double  denoise;           /* (0, 1], default 1.0 */
    double  mu_delta;          /* additive offset to empirical mu (default 0.0) */
    double  beta_alpha;        /* BETA only, > 0 (default 0.6; BETA57 ignores -> 0.5) */
    double  beta_beta;         /* BETA only, > 0 (default 0.6; BETA57 ignores -> 0.7) */
    double  tan_slope;         /* BONG_TANGENT stage-1 slope >= 0 (default 0.35; 0 -> linear) */
    double  tan_pivot;         /* BONG_TANGENT stage-1 pivot in [0, 1] (default 0.55) */
    int32_t tan_two_stage;     /* 0 = 1-stage, != 0 = 2-stage stitched atan S-curve */
    double  tan_middle;        /* 2-stage split step fraction in (0, 1) (default 0.5) */
    double  tan_middle_sigma;  /* 2-stage split sigma in (0, sigma_max); <= 0 -> 0.5 * sigma_max */
    double  tan_slope2;        /* BONG_TANGENT stage-2 slope >= 0 (default 0.35) */
    double  tan_pivot2;        /* BONG_TANGENT stage-2 pivot in [0, 1] (default 0.55) */
    double  lq_threshold;      /* LINEAR_QUADRATIC threshold_noise in (0, 1) (default 0.025) */
    int32_t lq_linear_steps;   /* LINEAR_QUADRATIC linear steps; <= 0 -> steps / 2 */
    double  sigma_min;         /* KL_OPTIMAL floor in (0, sigma_max) (default 0.01) */
    double  sigma_max;         /* upper sigma endpoint > 0 (default 1.0) */
} FditSchedParams;

typedef struct FditSamplerConfig {
    int32_t sampler_type;        /* FditSamplerType */
    int32_t res2m_bootstrap_2s;  /* 1 = use 2-stage RES-2S on step 0 of RES-2M (+1 total NFE) */
    double  res2s_c2;            /* RES-2S midpoint fraction in (0, 1] (default 0.5) */
    int32_t er_sde_max_stage;    /* ER-SDE multistep order in {1, 2, 3} (default 3) */
    double  er_sde_s_noise;      /* ER-SDE noise multiplier >= 0 (default 1.0) */
    double  er_sde_stop_sigma;   /* ER-SDE pure-ODE tail cutoff (no noise when s_next < cutoff; default 0.15) */
    double  ge_gamma;            /* GRAD_EST extrapolation gamma (default 1.75; paper 2.0) */
} FditSamplerConfig;

typedef struct FditSamplerStepPlan {
    double  c_x;                 /* coefficient on x_in */
    double  c_d0;                /* coefficient on d0 (current x0 or v, or x0_1 for RES-2S st1) */
    double  c_d1;                /* coefficient on d1 (prev x0/v, or x0_2 for RES-2S st1) */
    double  c_d2;                /* coefficient on d2 (prev2 x0 for ER-SDE stage 3) */
    double  c_n;                 /* coefficient on standard normal noise eps */
    double  sigma_eval;          /* sigma at which current velocity v was evaluated */
    double  sigma_mid;           /* midpoint sigma for stage 1 (0 if single-stage) */
    double  sigma_next;          /* target sigma of this step/substep */
    int32_t is_velocity_space;   /* 1 if d0/d1 are velocity v (EULER/GRAD_EST), 0 if data pred x0 */
    int32_t needs_second_stage;  /* 1 if step uses 2 NFE (RES-2S or RES-2M bootstrap step 0) */
    int32_t is_midpoint_stage;   /* 1 if this plan computes x_mid (keep x_in untouched!) */
    int32_t uses_noise;          /* 1 if c_n > 0.0 */
    int32_t er_sde_stage;        /* effective ER-SDE stage used (1..3), else 0 */
} FditSamplerStepPlan;

typedef struct fdit_sampler_state fdit_sampler_state_t;

/* ---- 1. Pure-CPU FP64 Schedulers (< 5 us, zero SciPy) ---- */

/* Exact regularized inverse incomplete beta I^{-1}_p(alpha, beta) (max_err <= 1e-13).
 * Returns NaN on invalid domain (alpha <= 0, beta <= 0, p not finite). */
FDIT_API double fdit_beta_ppf_f64(double p, double alpha, double beta);

FDIT_API void fdit_sched_default_params(FditSchedParams* out_params);

/* Writes (params->steps + 1) sigmas ending in exact 0.0. Returns 0 on success, negative on error. */
FDIT_API int32_t fdit_build_sigmas_f64(
    int32_t scheduler_type,
    const FditSchedParams* params,
    double* out_sigmas);

FDIT_API int32_t fdit_build_sigmas_f32(
    int32_t scheduler_type,
    const FditSchedParams* params,
    float* out_sigmas);

/* Slice a full decreasing schedule [full_steps + 1] for I2I or Distilled->Base cascade.
 *   - If sigma_start > 0: keeps sigma_start (prepended if strictly between grid points) and all
 *     strictly smaller points ending in 0.0.
 *   - Else uses denoise in (0, 1]: keeps last round(full_steps * denoise) steps (>= 1) + 0.0.
 *   - Writes (*out_steps + 1) entries into out_sigmas (must have max_out_len >= *out_steps + 1). */
FDIT_API int32_t fdit_slice_sigmas_denoise_f64(
    const double* full_sigmas,
    int32_t full_steps,
    double denoise,
    double sigma_start,
    double* out_sigmas,
    int32_t max_out_len,
    int32_t* out_steps);

FDIT_API int32_t fdit_slice_sigmas_denoise_f32(
    const float* full_sigmas,
    int32_t full_steps,
    float denoise,
    float sigma_start,
    float* out_sigmas,
    int32_t max_out_len,
    int32_t* out_steps);

/* ---- 2. Unified Flow-Matching Samplers (CPU Planner + CUDA-Graph-Safe GPU Kernel) ---- */

FDIT_API void fdit_sampler_default_config(FditSamplerConfig* out_cfg);

/* Pure-CPU FP64 coefficient planner for step_idx in [0, num_steps) and stage_idx in {0, 1}.
 * sigmas must have length (num_steps + 1) and be strictly decreasing while > 0 (sigmas[num_steps] >= 0). */
FDIT_API int32_t fdit_sampler_plan_step(
    const FditSamplerConfig* cfg,
    const double* sigmas,
    int32_t num_steps,
    int32_t step_idx,
    int32_t stage_idx,
    FditSamplerStepPlan* out_plan);

/* Capture-safe velocity -> data prediction: out_x0_f32[i] = x_f32[i] - sigma * v[i].
 * v_ptr is float* when v_is_bf16 == 0, or __nv_bfloat16* (uint16_t*) when v_is_bf16 != 0. */
FDIT_API int32_t fdit_vel_to_x0_f32(
    const float* x_f32,
    const void* v_ptr,
    int32_t v_is_bf16,
    float sigma,
    float* out_x0_f32,
    int64_t n,
    cudaStream_t stream);

/* Unified CUDA-Graph-capture-safe affine latent update (0 alloc, handles all 6 samplers!):
 *   cand = c_x * x_in[i] + c_d0 * d0[i] + c_d1 * d1[i] + c_d2 * d2[i] + c_n * noise[i]
 *   if spatial_mask_f32 != NULL (CHW layout [channels, mask_hw], n == channels * mask_hw):
 *     m = spatial_mask_f32[i % mask_hw]
 *     x_out[i] = (m <= 0 || !isfinite(m)) ? x_in[i] (0-ULP!) : x_in[i] + min(m,1) * (cand - x_in[i])
 *   else:
 *     x_out[i] = cand
 *   if x_next_bf16 != NULL: x_next_bf16[i] = f32_to_bf16_rn(x_out[i])
 * Safe for exact in-place x_in_f32 == x_out_f32; rejects partial overlaps with -2. */
FDIT_API int32_t fdit_sampler_affine_step_f32(
    const float* x_in_f32,
    float* x_out_f32,
    float c_x,
    const void* d0_ptr,
    int32_t d0_is_bf16,
    float c_d0,
    const float* d1_f32,
    float c_d1,
    const float* d2_f32,
    float c_d2,
    const float* noise_f32,
    float c_n,
    const float* spatial_mask_f32,
    int32_t mask_hw,
    int32_t channels,
    void* x_next_bf16,
    int64_t n,
    cudaStream_t stream);

/* Stateful convenience handle (allocates only the minimal FP32 history buffers needed). */
FDIT_API int32_t fdit_sampler_state_create(
    const FditSamplerConfig* cfg,
    int64_t num_elems,
    fdit_sampler_state_t** out_state);

FDIT_API int32_t fdit_sampler_state_reset(fdit_sampler_state_t* state);

FDIT_API void fdit_sampler_state_destroy(fdit_sampler_state_t* state);

/* Run one sampler step or substep (capture-safe after create!).
 *   - For single-stage steps: pass stage_idx = 0; updates x_f32 in-place (and optional x_next_bf16).
 *   - For 2-stage steps (RES_2S or RES_2M bootstrap step 0 when sig_next > 0):
 *       stage_idx = 0: reads x_f32 + v1, writes midpoint into x_stage_out_f32 (non-NULL, distinct
 *                      from x_f32) and optional x_next_bf16; keeps x_f32 intact!
 *       stage_idx = 1: reads x_stage_out_f32 + v2 (to form x0_2), updates x_f32 in-place
 *                      (and optional x_next_bf16). */
FDIT_API int32_t fdit_sampler_step(
    fdit_sampler_state_t* state,
    const double* sigmas,
    int32_t num_steps,
    int32_t step_idx,
    int32_t stage_idx,
    float* x_f32,
    const void* v_ptr,
    int32_t v_is_bf16,
    const float* noise_f32,
    const float* spatial_mask_f32,
    int32_t mask_hw,
    int32_t channels,
    float* x_stage_out_f32,
    void* x_next_bf16,
    cudaStream_t stream);

/* ---- 3. Training-Free Guidance Operators (Undistilled Base/Dev, FP32, Deterministic) ---- */

/* CFG-Zero* (arXiv:2503.18886):
 *   if zero_init != 0: v_out = 0
 *   else: s* = <v_c, v_u> / max(||v_u||^2, eps)  (exact deterministic FP64 2-pass reduction!)
 *         v_out = (1 - cfg_scale) * (s* * v_u) + cfg_scale * v_c
 * Pass scratch_dev (>= FDIT_GUIDANCE_SCRATCH_BYTES, 8-B aligned) for zero-alloc CUDA-Graph capture,
 * or NULL for auto temp alloc + stream sync (0 B leak). out_s_star_host_opt is nullable (syncs if set). */
FDIT_API int32_t fdit_guidance_cfg_zero_star_f32(
    const float* v_cond_f32,
    const float* v_uncond_f32,
    float* v_out_f32,
    int64_t n,
    float cfg_scale,
    int32_t zero_init,
    float eps,
    void* scratch_dev,
    size_t scratch_bytes,
    float* out_s_star_host_opt,
    cudaStream_t stream);

/* APG — Adaptive Projected Guidance (arXiv:2410.02416):
 *   diff = v_c - v_u
 *   if momentum_f32_opt != NULL: m = momentum_beta * m + diff; d = m; else d = diff
 *   if norm_threshold > 0 && ||d||_2 > norm_threshold: d *= norm_threshold / ||d||_2
 *   d_par = (<d, v_c> / ||v_c||^2) * v_c;  d_orth = d - d_par
 *   v_out = v_c + (cfg_scale - 1) * (eta * d_par + d_orth)
 * Pass scratch_dev (>= FDIT_GUIDANCE_SCRATCH_BYTES, 8-B aligned) for zero-alloc CUDA-Graph capture. */
FDIT_API int32_t fdit_guidance_apg_f32(
    const float* v_cond_f32,
    const float* v_uncond_f32,
    float* momentum_f32_opt,
    float* v_out_f32,
    int64_t n,
    float cfg_scale,
    float momentum_beta,
    float norm_threshold,
    float eta,
    void* scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream);

/* FreSca spatial DoG variant (arXiv:2504.02154, zero cuFFT!) on [channels, height, width] FP32:
 *   diff = v_c - v_u;  diff_low = gauss5x5_sep(diff);  diff_high = diff - diff_low
 *   v_out = v_u + cfg_scale * (s_low * diff_low + s_high * diff_high)
 * Pass scratch_dev (>= channels * height * width * sizeof(float), 4-B aligned) for zero-alloc capture. */
FDIT_API int32_t fdit_guidance_fresca_dog_f32(
    const float* v_cond_f32,
    const float* v_uncond_f32,
    float* v_out_f32,
    int32_t channels,
    int32_t height,
    int32_t width,
    float cfg_scale,
    float s_low,
    float s_high,
    void* scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream);

/* ---- 4. P2 Deterministic Noise Init & RF Cascade Helpers ---- */

/* Deterministic counter-based Philox4x32-10 Gaussian noise [channels, height, width] FP32.
 *   - color_mode: FDIT_NOISE_WHITE (0), FDIT_NOISE_PINK (1), FDIT_NOISE_PYRAMID (2).
 *   - color_alpha: blend weight in [0.0, 0.25] (ignored when color_mode == WHITE).
 *   - Re-normalized per channel in FP64 to exact mean = 0.0, std = 1.0 (when height * width >= 2).
 *   - Zero temp allocations; 100% CUDA-Graph capture-safe & cross-architecture deterministic. */
FDIT_API int32_t fdit_noise_init_rf_f32(
    float* out_f32,
    int32_t channels,
    int32_t height,
    int32_t width,
    uint64_t seed,
    uint64_t subsequence,
    int32_t color_mode,
    float color_alpha,
    cudaStream_t stream);

/* Rectified-Flow forward re-noising for I2I refine & Distilled->Base late-step cascade:
 *   x_t = (1 - sigma) * x0 + sigma * eps
 * Optional spatial_mask_f32 [mask_hw] (CHW [channels, mask_hw]): mask <= 0 locks out = x0 (0-ULP!).
 * Optional fused out_xt_bf16 output. Zero alloc; capture-safe; exact in-place out_xt_f32 == x0_f32 OK. */
FDIT_API int32_t fdit_rf_renoise_f32(
    const float* x0_f32,
    const float* eps_f32,
    float sigma,
    const float* spatial_mask_f32,
    int32_t mask_hw,
    int32_t channels,
    float* out_xt_f32,
    void* out_xt_bf16,
    int64_t n,
    cudaStream_t stream);

/* ---- 5. FM-36 E1-v2c Slice 1: LanPaint-RF (arXiv:2502.03491) + SARG guidance ---- */

/* LanPaint-RF inner-loop config (pure C11). Ranges are enforced by
 * fdit_lanpaint_plan_step (negative return on violation). */
typedef struct FditLanPaintConfig {
    int32_t num_inner_steps; /* [0..64], default 3 */
    double  step_size;       /* [0, 2], default 0.20 (inner OU step h) */
    double  friction;        /* (0, 1000], default 15.0 (FLD friction G) */
    double  lambda;          /* [-1, 32], default 5.0 (BiG weight; <= -1 disables BiG, 0 is pure RePaint) */
    double  beta;            /* [0, 4], default 1.0 (y-system step ratio h_y = beta*h) */
    double  sigma_min;       /* (0, 1], default 0.20 */
    double  sigma_max;       /* [sigma_min, 1], default 0.92 */
    double  noise_scale;     /* [0, 2], default 1.0 */
    double  big_score_clip;  /* default 3.0 (BiG push clip scale; <= 0 disables clipping) */
} FditLanPaintConfig;

/* FP64 planner output for one LanPaint-RF inner step. Phi_* are the exact
 * exponential-integrator transition matrices (x-system at h, y-system at
 * h_y = beta*h) and L_* their cancellation-free Cholesky factors of
 * I_2 - Phi*Phi^T (unit diffusion), so ||Phi*Phi^T + L*L^T - I||_max ~ 0.
 * active == 0 is a strict 0-ULP bypass (NULL v_ptr/y0/q_in/q_out allowed) and
 * carries num_inner_steps == 0. big_dev_max == big_score_clip * sigma.
 * lock_known_zero_ulp == 1 (beta == 0) enables strict bitwise mask locking. */
typedef struct FditLanPaintStepPlan {
    double sigma, one_minus_sigma;
    double lambda_eff, noise_scale, big_dev_max;
    double phi00_x, phi01_x, phi10_x, phi11_x;
    double l00_x, l10_x, l11_x;
    double phi00_y, phi01_y, phi10_y, phi11_y;
    double l00_y, l10_y, l11_y;
    int32_t active, num_inner_steps, lock_known_zero_ulp;
} FditLanPaintStepPlan;

FDIT_API void fdit_lanpaint_default_config(FditLanPaintConfig* out_cfg);

/* Plans one inner step at flow sigma in [cfg->sigma_min, cfg->sigma_max].
 * Returns 0 on success, -1 on NULL, -2 on invalid config/sigma/coefficients,
 * -99 on unexpected exception. */
FDIT_API int32_t fdit_lanpaint_plan_step(
    const FditLanPaintConfig* cfg,
    double sigma,
    FditLanPaintStepPlan* out_plan);

/* One LanPaint-RF inner step over n = channels * mask_hw latent elements.
 * z_in/q_in may alias z_out/q_out exactly (in-place); partial overlaps rejected.
 * v_ptr is FP32 or BF16 (v_is_bf16). mask_lat_f32 [mask_hw] broadcasts over
 * channels; where lock_known_zero_ulp && (m <= 0 || !isfinite(m)) the element
 * is a strict 0-ULP bitwise copy of z_in/q_in. In the blend path m == 1 selects
 * the x-system and m == 0 the BiG y-system; mask_lat_f32 == NULL is a pure
 * x-system (w == 0.0, no BiG y-system). y0_f32 is required (non-NULL) iff
 * !bypass && mask_lat_f32 != NULL && plan->lambda_eff > -1.0: lambda == -1.0
 * sets C_y == C_x (disables BiG, ignores y0), lambda == 0.0 is pure RePaint
 * (C_y = (1-sigma)*y0), and lambda > 0.0 applies the BiG push clamped to
 * [-big_dev_max, +big_dev_max] when big_dev_max > 0. reset_momentum != 0 zeroes q.
 * Box-Muller noise via Philox4x32-10 (zero noise VRAM, graph-capture safe). */
FDIT_API int32_t fdit_lanpaint_inner_step_f32(
    const FditLanPaintStepPlan* plan,
    const float* z_in_f32,
    const float* q_in_f32,
    const void* v_ptr,
    int32_t v_is_bf16,
    const float* y0_f32,
    const float* mask_lat_f32,
    int32_t mask_hw,
    int32_t channels,
    int32_t reset_momentum,
    uint64_t seed,
    uint64_t subsequence,
    float* z_out_f32,
    float* q_out_f32,
    void* z_next_bf16,
    int64_t n,
    cudaStream_t stream);

/* SARG guidance: v_out = v_base + rm_guidance_scale * m * clip(v_aas - v_base, +/-diff_clip).
 * Where rm_guidance_scale == 0 or (m <= 0 || !isfinite(m)) the element is a raw
 * bit-copy of v_base. spatial_mask_f32 [mask_hw] broadcasts over channels. */
FDIT_API int32_t fdit_guidance_sarg_f32(
    const void* v_base_ptr,
    const void* v_aas_ptr,
    int32_t v_is_bf16,
    float rm_guidance_scale,
    float diff_clip,
    const float* spatial_mask_f32,
    int32_t mask_hw,
    int32_t channels,
    float* v_out_f32,
    void* v_out_bf16,
    int64_t n,
    cudaStream_t stream);

/* ---- 6. Wave FD-W13: FCEdit — Frequency-Calibrated Endpoint Correction
 *       (arXiv:2611.37258, "Frequency-Calibrated Endpoint Correction for
 *       Source-Consistent Inversion-Free Flow Editing") — pure CUDA, ZERO cuFFT ---- */

/* Pure-C11 FCEdit config. Paper defaults via fdit_fcedit_default_config:
 *   alpha=0.25f, beta=2.0f, n0=0.05f, tau=2.0f, nu=1.0f, eps=1e-6f,
 *   enable_sgd=1, reserved=0. */
typedef struct FditFcEditConfig {
    float   alpha;       /* correction gain u_corr = alpha * delta_bar          */
    float   beta;        /* signal spectrum exponent S_beta(r) ~ r^-beta        */
    float   n0;          /* noise floor scale                                   */
    float   tau;         /* noise time exponent (t^tau)                         */
    float   nu;          /* noise radial exponent (r^-nu)                       */
    float   eps;         /* numerical epsilon                                   */
    int32_t enable_sgd;  /* mask-free soft gate decomposition (!=0 enables SGD) */
    int32_t reserved;    /* must be 0                                           */
} FditFcEditConfig;

/* Max supported latent spatial dimension for the exact separable 2D DCT-II path. */
#define FDIT_FCEDIT_MAX_SPATIAL_DIM 256

FDIT_API void fdit_fcedit_default_config(FditFcEditConfig* out);

/* Zero-cuFFT FCEdit step on CHW FP32 [C, H, W] latents (exact orthonormal separable
 * 2D DCT-II / IDCT-II in dynamic SMEM — real-to-real, works for ALL even/odd H,W <= 256):
 *   delta_i   = x_src - Z_edit + t_i * (v_tar_cfg - v_src_cond)
 *   u_edit    = dt_i * (v_tar_cfg - v_src_cfg)
 *   W(t,r)    = ((1-t)^2 S_beta(r)) / ((1-t)^2 S_beta(r) + n0 t^tau max(r,r_min)^-nu),
 *               S_beta normalized so DC S_beta(0) = 1, r = hypot(ky/H, kx/W)
 *   delta_bar = IDCT2( (W(t_i,r)/max(c_w,1e-6)) * DCT2(delta_i) );  u_corr = alpha*delta_bar
 *   SGD (enable_sgd != 0): per pixel p over channels c:
 *     proj = <v_tar_cfg,v_src_cfg> / max(||v_src_cfg||_2^2, eps); v_perp = v_tar_cfg - proj*v_src_cfg
 *     E_edit = sqrt(mean_c((dt_i*v_perp)^2)); E_corr = sqrt(mean_c(delta_bar^2))
 *     G(p) = E_edit / (E_edit + alpha*E_corr + eps)  (written to d_out_gate_opt[p] if non-NULL)
 *   enable_sgd == 0 -> G(p) = 1.0 recorded in the gate buffer and the full
 *   paper-ablation update applied: Z_edit <- Z_edit + u_edit + u_corr.
 *   Otherwise (in place): Z_edit <- Z_edit + G*u_edit + (1-G)*u_corr.
 *
 * Returns: 0 success; -1 NULL/bad args; -2 invalid dims (C<=0 or H/W outside
 * [1, FDIT_FCEDIT_MAX_SPATIAL_DIM]) / non-finite scalar; -3 insufficient workspace
 * (ws_bytes < 2*C*H*W*sizeof(float)); -4 internal CUDA error (launch / temp alloc).
 * d_workspace_opt == NULL -> clean internal temp alloc + stream sync (0 B leak,
 * CUDA-Graph capture-safe when a workspace of >= the size above is supplied). */
FDIT_API int32_t fdit_fcedit_step_f32(
    const FditFcEditConfig* cfg,
    float* d_z_edit,
    const float* d_x_src,
    const float* d_v_src_cfg,
    const float* d_v_tar_cfg,
    const float* d_v_src_cond,
    float* d_out_gate_opt,
    int32_t channels,
    int32_t height,
    int32_t width,
    float t_i,
    float dt_i,
    float c_w,
    void* d_workspace_opt,
    size_t ws_bytes,
    cudaStream_t stream);

/* ==========================================================================
 * Wave FD-W14a — DecFlowEdit (arXiv:2609.34237, "Self-Localized Flow-Based
 * Image Editing via Guidance Decoupling"): zero-dependency, pure-CUDA,
 * STACK:0 LOCAL:0 latent-space primitives on CHW FP32 [C, H, W] latents.
 * ======================================================================== */

typedef struct FditDecFlowConfig {
    float   q_lo;            /* lower quantile in [0, 0.5) (default 0.10f) */
    float   q_hi;            /* upper quantile in (q_lo, 1] (default 0.90f) */
    float   tau;             /* sigmoid midpoint in [0, 1] (default 0.50f) */
    float   sharpness;       /* sigmoid scale s > 0 (default 0.10f) */
    float   lambda_bg;       /* residual background update weight in [0, 1] (default 0.0f) */
    int32_t blur_radius;     /* optional 2D box/separable spatial smooth radius in [0, 8] (default 1) */
    float   eps;             /* denominator floor > 0 (default 1e-6f) */
    int32_t reserved;        /* must be 0 */
} FditDecFlowConfig;

/* Writes DecFlow defaults into *out_cfg (no-op on NULL):
 * q_lo=0.10f, q_hi=0.90f, tau=0.50f, sharpness=0.10f, lambda_bg=0.0f,
 * blur_radius=1, eps=1e-6f, reserved=0. */
FDIT_API void fdit_decflow_default_config(FditDecFlowConfig* out_cfg);

/* Step 1/3 — guidance-decoupled prior accumulation over CHW:
 *   step_idx == 0 : accum[i]  = weight * (v_tar_nocfg[i] - v_src_nocfg[i])
 *   step_idx >  0 : accum[i] += weight * (v_tar_nocfg[i] - v_src_nocfg[i])
 * Supports const-const aliasing d_v_tar_nocfg == d_v_src_nocfg; rejects any
 * overlap involving the mutable accum buffer, 4 B misalignment, non-finite
 * weight, negative step_idx and non-positive dims with -2. 0 B workspace,
 * CUDA-Graph safe.
 * Returns: 0 success; -1 NULL arg; -2 invalid args/dims/scalar/overlap/alignment;
 *          -4 internal CUDA error. */
FDIT_API int32_t fdit_decflow_accum_prior_f32(
    const float* d_v_tar_nocfg, const float* d_v_src_nocfg,
    float* d_accum_delta_chw,
    int32_t channels, int32_t height, int32_t width,
    int32_t step_idx, float weight,
    cudaStream_t stream);

/* Step 2/3 — self-localized edit mask from the accumulated prior delta:
 *   E(x) = ||accum(:, y, x)||_2 in FP64 across C -> d_out_energy_hw (raw E, FP32);
 *   A(x) = separable clamp-to-edge box smooth of E with radius cfg->blur_radius
 *          (FP64 host pass); empirical q_lo/q_hi = exact deterministic
 *          linear-interpolated quantiles of A over the sorted host copy
 *          (requires H*W <= 65536); if q_hi - q_lo <= cfg->eps the mask is a
 *          uniform 0.0 fill; otherwise
 *     E_tilde = clip((A - q_lo)/max(q_hi - q_lo, eps), 0, 1),
 *     M(x)    = sigmoid((E_tilde - tau) / sharpness) in [0, 1].
 * Rejects NULL cfg/buffers (-1); invalid cfg / reserved != 0 / bad dims /
 * H*W > 65536 / mutable overlaps / 4 B misalignment (-2). The internal temp
 * buffer is freed before return -> 0 B VRAM leak. d_out_energy_hw receives the
 * RAW pre-smooth energy E(x).
 * Returns: 0 success; -1 NULL arg; -2 invalid args/cfg/dims/overlap/alignment;
 *          -4 internal CUDA error. */
FDIT_API int32_t fdit_decflow_build_mask_f32(
    const FditDecFlowConfig* cfg,
    const float* d_accum_delta_chw,
    float* d_out_energy_hw,
    float* d_out_mask_hw,
    int32_t channels, int32_t height, int32_t width,
    cudaStream_t stream);

/* Step 3/3 — decoupled masked Euler update in place on z_edit:
 *   z_edit[c,p] += dt_step * (lambda_bg + (1 - lambda_bg) * M[p])
 *                 * (v_tar_cfg[c,p] - v_src_cfg[c,p]).
 * Allows const-const aliasing among the three read-only buffers; rejects any
 * overlap involving the mutable z_edit buffer, misalignment, invalid cfg and
 * non-finite dt_step with -2. 0 B workspace, CUDA-Graph safe (pure kernel
 * launch on the supplied stream).
 * Returns: 0 success; -1 NULL arg; -2 invalid args/cfg/dims/scalar/overlap/alignment;
 *          -4 internal CUDA error. */
FDIT_API int32_t fdit_decflow_apply_update_f32(
    const FditDecFlowConfig* cfg,
    float* d_z_edit_chw,
    const float* d_v_tar_cfg, const float* d_v_src_cfg,
    const float* d_mask_hw,
    int32_t channels, int32_t height, int32_t width,
    float dt_step,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FERRITE_DIT_SAMPLERS_H */
