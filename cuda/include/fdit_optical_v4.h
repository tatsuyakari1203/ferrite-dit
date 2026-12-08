/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Wave 1 Lane A (P5 + P6 + P7): Native V4.1 Optical Pipeline, BFL VAE Firefly
 * Despiker + TPDF Quantization Dithering, SeedVR2 Optical Knobs & Mitchell-Netravali
 * Anti-Ringing Resize, and Objective Optical Quality Rubric.
 *
 * Additive C11-clean public header (zero edits to ferrite_dit_api.h / fdit_seedvr2.h).
 * Portable across Windows (MSVC /W4, clang-cl .dll) and Linux (GCC/Clang .so).
 * Targets Ampere (sm_80, sm_86), Ada (sm_89), and Blackwell (sm_120).
 */
#ifndef FDIT_OPTICAL_V4_H
#define FDIT_OPTICAL_V4_H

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

/* Forward declarations matching ferrite_dit_api.h / fdit_seedvr2.h without forcing header order. */
typedef struct FditFlux2Vae FditFlux2Vae;
typedef struct FditSeedVr2UpscaleParams FditSeedVr2UpscaleParams;
typedef struct FditSeedVr2UpscaleStats FditSeedVr2UpscaleStats;

/* ---- Status codes (0 = OK, negative = error) ---- */
#define FDIT_OPT_OK            0
#define FDIT_OPT_ERR_ARG      -1
#define FDIT_OPT_ERR_CUDA     -2
#define FDIT_OPT_ERR_OOM      -3
#define FDIT_OPT_ERR_INTERNAL -4

/* ============================================================================
 * P5: FLUX.2 VAE Firefly Despiker & TPDF Quantization Dithering
 *     (implemented in cuda/src/fdit_flux2_vae.cu)
 * ============================================================================ */

typedef enum FditDespikeMode {
    FDIT_DESPIKE_ISOLATED_8N = 0, /* Single-pass 8-neighbor isolated 1-px emerald/chroma despike (0% FP, race-free in-place!) */
    FDIT_DESPIKE_STAGE0_V4   = 1  /* Multi-pass Oklab 3x3 + 3x3 + 5x5 Stage-0 V4 impulse despike (cleans 2-3 px clumps) */
} FditDespikeMode;

typedef struct FditVaeDespikeConfig {
    int32_t mode;                  /* FditDespikeMode (default FDIT_DESPIKE_ISOLATED_8N = 0) */
    int32_t input_is_linear;       /* 1 = linear RGB [0,1], 0 = sRGB [0,1] (default 0) */
    float   dgr_thresh;            /* Isolated excess (G-R) - max8(G-R) in sRGB [0,1] (default 14/255 ~= 0.0549f) */
    float   dgb_thresh;            /* Isolated excess (G-B) - max8(G-B) in sRGB [0,1] (default 6/255 ~= 0.0235f) */
    float   emerald_cos_min;       /* Cosine threshold against BFL ch=51/29 [-1, +0.43, -0.18] dir (default 0.72f; <=0 disables cos path) */
    float   emerald_vec_min;       /* Min sRGB L2 residual ||rgb - med8|| for cosine emerald trigger (default 0.055f) */
    int32_t enable_oklab_impulse;  /* 1 = also despike non-green isolated 1-px Oklab (a*,b*) spikes (default 0 in 8N, 1 in STAGE0_V4) */
    float   oklab_ab_thresh;       /* Oklab (a, b) impulse threshold (default 0.018f) */
    float   oklab_l_thresh;        /* Oklab L* impulse threshold when chroma is flagged (default 0.055f) */
    float   lip_guard_a;           /* Legacy optional red-lip guard (superseded by accent_chroma_tol; default 0.058f) */
    float   neighbor_spread_max;   /* Max allowed 8-neighbor (G-R) span for isolated 1-px check; <=0 disables (default 0.0f) */
    float   accent_chroma_tol;     /* Generalized 3x3 chroma-region guard: >=3 matching px within tol skips median (default 0.025f; <=0 disables) */
    float   lin_emerald_thresh;    /* Linear-RGB opposite-sign emerald firefly threshold dG>+t && dR<-t (default 0.04f) */
} FditVaeDespikeConfig;

typedef enum FditDitherMode {
    FDIT_DITHER_TPDF_PHILOX = 0,   /* Counter-based Philox triangular PDF [-1, +1] LSB (unbiased, strip-invariant) */
    FDIT_DITHER_TPDF_IGN    = 1,   /* Interleaved Gradient Noise high-pass triangular PDF [-1, +1] LSB */
    FDIT_DITHER_NONE        = 2    /* Standard nearest-even rounding without dither */
} FditDitherMode;

FDIT_API void fdit_vae_despike_default_config(FditVaeDespikeConfig* cfg);

/* Workspace bytes required for fdit_vae_despike_rgb_f32 (0 on invalid dims/mode).
 * For FDIT_DESPIKE_ISOLATED_8N, returns 256-byte aligned width*height*3*sizeof(float) so callers
 * can pass d_ws for race-free, zero-allocation in-place (d_in == d_out) staging; out-of-place
 * ISOLATED_8N does not require d_ws. */
FDIT_API size_t fdit_vae_despike_ws_bytes(int32_t width, int32_t height, int32_t mode);

/* GPU 8-neighbor isolated 1-px BFL VAE green-firefly (or V4 Stage-0 multi-pass) despiker.
 * d_in_rgb_f32, d_out_rgb_f32: 4-byte aligned device pointers to HWC [height, width, 3] FP32 [0,1].
 * Exact in-place (d_in_rgb_f32 == d_out_rgb_f32) is supported via immutable source staging into
 * d_ws (100% race-free across CTA boundaries and bit-exact with out-of-place). Partial overlap rejected.
 * d_ws must be 16-byte aligned when non-NULL (returns FDIT_OPT_ERR_ARG otherwise).
 * For zero-allocation CUDA-Graph capture, pass a pre-allocated 16-byte aligned d_ws of size
 * fdit_vae_despike_ws_bytes(width, height, mode) whenever d_in == d_out or mode == STAGE0_V4
 * (if d_ws is NULL, a transient staging buffer is allocated and stream-synchronized).
 * out_replaced_count_host may be NULL (when NULL with d_ws provided, zero sync -> graph-safe!). */
FDIT_API int32_t fdit_vae_despike_rgb_f32(
    const float* d_in_rgb_f32,
    float* d_out_rgb_f32,
    int32_t width,
    int32_t height,
    const FditVaeDespikeConfig* cfg,
    void* d_ws,
    size_t ws_bytes,
    uint64_t* out_replaced_count_host,
    cudaStream_t stream);

/* Enable/disable optional post-decode despiking on an FditFlux2Vae handle (default 0 = off,
 * preserving bit-exact backwards compatibility for existing callers). cfg may be NULL for default. */
FDIT_API int32_t fdit_flux2_vae_set_despike(
    FditFlux2Vae* vae,
    int32_t enable,
    const FditVaeDespikeConfig* cfg);

/* Query current despike toggle on an FditFlux2Vae handle (returns 0 or 1; negative on error). */
FDIT_API int32_t fdit_flux2_vae_get_despike(const FditFlux2Vae* vae);

/* GPU TPDF 8-bit quantization dithering (linear or sRGB float [0,1] -> uint8 [0,255]).
 * Uses absolute coordinates (x + x_offset, y + y_offset) for 0-seam tiled/striped output.
 * CUDA-Graph capture-safe (zero host sync, zero allocations). */
FDIT_API int32_t fdit_quantize_rgb_f32_to_u8_tpdf(
    const float* d_in_rgb_f32,
    uint8_t* d_out_rgb_u8,
    int32_t width,
    int32_t height,
    int32_t input_is_linear,
    int32_t x_offset,
    int32_t y_offset,
    uint32_t seed,
    int32_t dither_mode,
    cudaStream_t stream);

/* ============================================================================
 * P6: SeedVR2 Optical Extensions, Clamped Mitchell-Netravali Resize & Soft-Knee
 *     (implemented in cuda/src/fdit_seedvr2.cu)
 * ============================================================================ */

typedef struct FditSeedvr2OptConfig {
    float   input_noise_scale;      /* Default 0.0f (Gaussian jitter on input before VAE encode; >=0) */
    float   latent_noise_scale;     /* Default 0.0f (0.05..0.12 softens 7B-sharp crunch on portraits; >=0) */
    float   latent_soft_knee_sigma; /* Default 0.0f (0 disables; e.g. 5.0f compresses >K*sigma spikes) */
    float   latent_soft_knee_width; /* Default 1.0f (transition width s in sigma units, >0) */
    float   resize_ar_strength;     /* Default 0.85f ([0,1] local min/max anti-ringing clamp strength) */
    int32_t resize_linear_light;    /* Default 1 (1 = resize in linear RGB, 0 = resize in sRGB) */
} FditSeedvr2OptConfig;

FDIT_API void fdit_seedvr2_opt_default_config(FditSeedvr2OptConfig* cfg);

/* Set/get process-default optical config used by unmodified fdit_seedvr2_upscale_rgb8().
 * Thread-safe (mutex-guarded). Passing NULL resets defaults. */
FDIT_API int32_t fdit_seedvr2_set_default_opt_config(const FditSeedvr2OptConfig* cfg);
FDIT_API int32_t fdit_seedvr2_get_default_opt_config(FditSeedvr2OptConfig* out_cfg);

/* Resolve effective SeedVR2 upscale knobs (honors exact 0.0f; negative values map to defaults
 * noise_scale=1.0f, lab_lum_weight=0.8f; lab_lum_weight clamped to <= 1.0f). */
FDIT_API int32_t fdit_seedvr2_resolve_upscale_knobs(
    const FditSeedVr2UpscaleParams* params_in,
    float* out_noise_scale,
    float* out_lab_lum_weight);

/* Extended SeedVR2 E2E upscaler taking explicit per-call FditSeedvr2OptConfig (opt_cfg may be NULL). */
FDIT_API int32_t fdit_seedvr2_upscale_rgb8_opt(
    const char* dit_safetensors_path,
    const char* vae_safetensors_path,
    const uint8_t* in_rgb8_hwc_host,
    int32_t in_width,
    int32_t in_height,
    const FditSeedVr2UpscaleParams* params_in,
    const FditSeedvr2OptConfig* opt_cfg,
    uint8_t* out_rgb8_hwc_host,
    FditSeedVr2UpscaleStats* out_stats,
    cudaStream_t stream);

/* Clamped Mitchell-Netravali (B=1/3, C=1/3) separable resize (host RGB8 HWC -> NCHW FP32 [0,1])
 * with scaled support radius r = 2 * max(1, src/dst), OOB border tap folding, and local [min, max]
 * anti-ringing clamp. Rejects single-pass downscale ratio > 64x (src > 64 * dst) with FDIT_OPT_ERR_ARG. */
FDIT_API int32_t fdit_seedvr2_resize_mitchell_rgb8_to_f32(
    const uint8_t* src_rgb8_hwc_host,
    int32_t src_w,
    int32_t src_h,
    float* dst_nchw_f32_host,
    int32_t dst_w,
    int32_t dst_h,
    float ar_strength,
    int32_t linear_light);

/* Pre-decode latent soft-knee outlier spike clamp:
 * For |z| <= t (= knee_sigma * rms_c): exact 0 change.
 * For |z| >  t: sign(z) * (t + s * tanh((|z| - t) / s)), s = knee_width_sigma * rms_c.
 * Works in-place on host (is_device_ptr == 0) or device (is_device_ptr != 0) NCHW [C, H, W] FP32. */
FDIT_API int32_t fdit_seedvr2_latent_soft_knee_f32(
    float* lat_nchw_f32,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    float knee_sigma,
    float knee_width_sigma,
    int32_t is_device_ptr,
    cudaStream_t stream);

/* ============================================================================
 * P7: Native CUDA V3 (1x) + V4.1 (1.4x Supersample) Optical Chain, MKS2021
 *     Resampler & Objective Optical Quality Rubric
 *     (implemented in cuda/src/fdit_darkroom_fx.cu)
 * ============================================================================ */

typedef enum FditOpticalPreset {
    FDIT_OPT_PRESET_V3_FAST         = 0, /* 1x native fast de-diffusion + RL + V4.2-balanced 3D-Pop + Bayer noise */
    FDIT_OPT_PRESET_V41_SUPERSAMPLE = 1, /* 1.4x supersample default (baked with V4.2-balanced 3D-Pop!) */
    FDIT_OPT_PRESET_V42_BALANCED    = 1, /* Alias for default V4.2-balanced 3D-Pop preset */
    FDIT_OPT_PRESET_V42_LEICA_POP   = 2, /* 1.4x supersample + stronger Leica-Pop mid-band 3D relief */
    FDIT_OPT_PRESET_V41_LEGACY      = 3  /* Exact V4.1 bit-neutral (enable_3dpop=0, pop_strength=0.0f) */
} FditOpticalPreset;

typedef enum FditSkinMode {
    FDIT_SKIN_OFF      = 0, /* Disable skin mask (w_skin = 0 everywhere; ideal for scenes/macro/food) */
    FDIT_SKIN_AUTO_WB  = 1, /* Grey-world + highlight-anchored illuminant WB + tight Oklab hue/chroma wedge */
    FDIT_SKIN_FACE_ROI = 2  /* Explicit caller-provided soft ellipse/box face ROIs (e.g. from mediapipe_face) */
} FditSkinMode;

typedef struct FditFaceRoi {
    float   x0;      /* Left coordinate in output (or target) image pixels */
    float   y0;      /* Top coordinate in pixels */
    float   x1;      /* Right coordinate in pixels (must satisfy x1 > x0) */
    float   y1;      /* Bottom coordinate in pixels (must satisfy y1 > y0) */
    float   weight;  /* Soft mask weight in [0, 1] */
    int32_t is_box;  /* 0 = soft ellipse (default), 1 = soft rounded box */
} FditFaceRoi;

typedef struct FditOpticalV4Config {
    /* I/O transfer flags */
    int32_t input_is_srgb;          /* 1 = input/ref are sRGB [0,1]; 0 = already linear RGB [0,1] (default 0) */
    int32_t output_as_srgb;         /* 1 = write sRGB [0,1]; 0 = write linear RGB [0,1] (default 0) */
    int32_t x_offset;               /* Global strip X origin for deterministic noise (default 0) */
    int32_t y_offset;               /* Global strip Y origin for deterministic noise (default 0) */

    /* Stage 0: optional isolated 1-px firefly despike on input (and ref when provided) */
    int32_t enable_despike;         /* 1 = enable Stage-0 isolated 1-px despike (default 1) */
    float   despike_dgr_thresh;     /* Default 14/255 ~= 0.0549f */
    float   despike_dgb_thresh;     /* Default 6/255 ~= 0.0235f */

    /* Stage 2: Structure-tensor coherence + orthogonal weave/corner protection */
    float   st_sigma_d;             /* Derivative Gaussian sigma (default 0.7f) */
    float   st_sigma_i;             /* Integration Gaussian sigma (default 1.6f) */
    float   coh_e_lo;               /* Coherence reliability energy lo (default 0.008f) */
    float   coh_e_hi;               /* Coherence reliability energy hi (default 0.026f) */
    float   edge_e_lo;              /* Strong edge protection lo (default 0.022f) */
    float   edge_e_hi;              /* Strong edge protection hi (default 0.052f) */
    float   corner_lam2_lo;         /* sqrt(lam2) corner-weave ramp lo (default 0.0022f) */
    float   corner_lam2_hi;         /* sqrt(lam2) corner-weave ramp hi (default 0.0075f) */
    float   corner_ratio_lo;        /* lam2/(lam1+eps) isotropy ramp lo (default 0.28f) */
    float   corner_ratio_hi;        /* lam2/(lam1+eps) isotropy ramp hi (default 0.55f) */
    float   weave_ortho_lo;         /* Cross-dir periodicity P_ortho ramp lo (default 1.35f) */
    float   weave_ortho_hi;         /* Cross-dir periodicity P_ortho ramp hi (default 2.40f) */

    /* Stage 3 & 4: Oklab L-guided chroma NR + low-freq-only chroma lock to optional Stage-1 ref */
    int32_t enable_chroma_filter;   /* 1 = enable (default 1) */
    int32_t guided_radius;          /* Separable box radius 1..6 (default 3) */
    float   guided_eps;             /* Guided filter regularization (default 0.0018f) */
    float   chroma_lock_sigma;      /* Low-freq reference lock sigma in px at target scale (default 9.0f) */
    float   chroma_moire_strength;  /* Extra neutral/bokeh moire residual attenuation [0,1] (default 0.85f) */
    float   chroma_moire_floor;     /* Moire residual retention floor for ra_g2 (default 0.60f) */
    float   chroma_accent_protect;  /* Small vivid accent chroma protection [0,1] (default 1.0f) */

    /* Stage 5: 3-level A-Trous [1,4,6,4,1]/16 B-spline wavelet BayesShrink (single pass, NO dup post-MKS!) */
    int32_t enable_wavelet_denoise; /* 1 = enable (default 1) */
    float   d2_sigma_mult;          /* BayesShrink MAD multiplier (default 1.15f) */
    float   d2_thresh_cap;          /* Hard cap on soft-threshold T (default 0.045f) */
    float   subject_d2_gain;        /* In-focus flat matte subject d2 gain (default 0.55f) */
    float   subject_d2_cap;         /* Hard cap on in-focus subject g_d2 (default 0.55f) */
    float   skin_d2_gain;           /* In-focus skin d2 gain (default 0.24f; preserves silky pores!) */
    float   skin_d3_gain;           /* In-focus skin d3 gain (default 0.18f) */
    float   skin_d1_gain;           /* In-focus skin d1 gain (default 0.0f; 1-2px pores 100% untouched!) */
    float   bokeh_d2_max;           /* Smooth out-of-focus bokeh d2 max gain (default 0.95f) */
    float   d1_bokeh_gain;          /* d1 fine noise calm strictly inside smooth bokeh (default 0.08f) */
    float   subject_d3_gain;        /* In-focus flat matte subject d3 gain (default 0.35f) */
    float   bokeh_d3_max;           /* Smooth out-of-focus bokeh d3 max gain (default 0.95f) */

    /* Stage 6: Skin mask mode (OFF / AUTO_WB / FACE_ROI) with hue wedge + area cap */
    int32_t skin_mode;              /* FditSkinMode (default FDIT_SKIN_AUTO_WB = 1) */
    float   skin_wb_strength;       /* Illuminant WB normalization strength in [0,1] (default 0.85f) */
    float   skin_area_cap;          /* Auto-fallback mean(w_skin_raw) cap (default 0.32f) */
    const FditFaceRoi* face_rois;   /* Host array of face ROIs (used when skin_mode == FDIT_SKIN_FACE_ROI) */
    int32_t num_face_rois;          /* Number of entries in face_rois (max 64) */

    /* Stage 7: Linear-light Magic Kernel Sharp 2021 downsample (active when in != out dims) */
    float   mks_ar_strength;        /* Anti-ringing local 3x3 [min,max] clamp strength [0,1] (default 1.0f) */
    float   mks_ar_overshoot;       /* Soft-knee margin ar_lim_L in Oklab L* (default 0.014f; 0 = strict clamp) */

    /* Stage 8: Damped linear-light Richardson-Lucy deconvolution (de-stacked, gamut-safe!) */
    int32_t enable_rl;              /* 1 = enable (default 1) */
    int32_t rl_iters;               /* Iterations 0..4 (default 2) */
    float   rl_sigma;               /* Gaussian PSF sigma in px (default 0.45f V4.1, 0.58f V3) */
    float   rl_noise_lo_mult;       /* Noise damping smoothstep lo * sigma_n (default 2.0f) */
    float   rl_noise_hi_mult;       /* Noise damping smoothstep hi * sigma_n (default 5.0f) */
    float   rl_halo_cap;            /* Max Oklab L* overshoot cap (default 0.028f) */
    float   rl_halo_span_frac;      /* Contrast-proportional halo clamp frac * loc_span (default 0.14f) */
    float   rl_strength;            /* Overall damping blend [0,1] (default 1.0f; use 0.75f for 3 iters) */

    /* Stage 9: Perceptually calibrated 1-px Linear-RGB Poisson-Gaussian Bayer shot noise */
    int32_t enable_bayer_noise;     /* 1 = enable (default 1) */
    float   noise_sigma_0;          /* Linear photon shot noise scale (default 0.0068f; 0 disables) */
    float   noise_gamma;            /* Luminance power exponent pow(max(Y, floor), gamma) (default 0.62f) */
    float   noise_read_floor;       /* Electronic read-noise floor in linear Y (default 0.004f) */
    float   noise_gain_r;           /* Bayer R gain (default 1.05f) */
    float   noise_gain_g;           /* Bayer G gain (default 0.70f; 2x photosites cleanest) */
    float   noise_gain_b;           /* Bayer B gain (default 1.25f) */
    float   noise_luma_frac;        /* Achromatic variance fraction (default 0.92f -> <=8% chroma!) */
    float   noise_bokeh_mult;       /* Smooth bokeh noise multiplier (default 0.75f) */
    float   noise_skin_mult;        /* Focused skin noise multiplier (default 1.10f) */
    uint32_t noise_seed;            /* Deterministic Philox RNG seed (default 101u) */

    /* Output soft linear highlight shoulder (preserves chromaticity above knee) */
    int32_t highlight_shoulder_enable; /* 1 = enable (default 1), 0 = disable */
    float   highlight_shoulder_knee;   /* Default 0.90f: Y_s = knee + (1-knee)*tanh((Y-knee)/(1-knee)) */

    /* Stage 8b: V4.2 3D-Pop coherence/focus-gated mid-band Oklab L* relief + C^inf shadow toe
     * (appended after offset 272; set enable_3dpop=0 or pop_strength=0.0f for exact V4.1 0-ULP output!) */
    int32_t enable_3dpop;              /* 1 = enable (default 1 in V3/V4.2 presets; 0 in V41_LEGACY) */
    float   pop_strength;              /* Master slider [0.0, 2.0] (0.0f = exact V4.1 bit-neutral!) */
    float   pop_k_b3;                  /* Mid-band octave b3 (g2-g4, 4-8px) gain (bal=0.2866f, leica=0.4719f) */
    float   pop_k_b4;                  /* Mid-band octave b4 (g4-g8, 8-16px) gain (bal=0.0681f, leica=0.1239f) */
    float   pop_toe_s;                 /* C^inf shadow-anchor pull [0, 0.5] (bal=0.0781f, leica=0.0891f) */
    float   pop_halo_cap;              /* Soft tanh limiter on |dL| (bal=0.040f, leica=0.048f) */
    float   pop_skin_mult;             /* Skin relief multiplier [0.0, 1.0] (default 0.25f -> <=0.25x!) */
} FditOpticalV4Config;

typedef struct FditOpticalRubric {
    int64_t firefly_cnt;            /* Isolated 3x3 cross-channel opposite-sign firefly count (0 FP on vivid accents!) */
    double  moire_ab_std;           /* High-pass Oklab chroma (a*, b*) combined RMS std */
    double  flat_rms;               /* Oklab L* high-pass RMS (sigma=12 ramp removed) */
    double  clump_fine_ratio;       /* std(G_1.4 - G_4.2) / max(std(L - G_1.4), eps) */
    double  ac1_h;                  /* Horizontal lag-1 autocorrelation of (L - G_4.2) */
    double  ac1_v;                  /* Vertical lag-1 autocorrelation of (L - G_4.2) */
    double  esf_10_90_p20_px;       /* 20th-percentile perpendicular 10%-90% ESF rise width (px) */
    double  esf_10_90_med_px;       /* Median perpendicular 10%-90% ESF rise width (px) */
    double  nyquist_pct;            /* Radial 2D DFT energy % in [0.30, 0.48] cycles/px */
    double  weave_hf_energy;        /* High-freq 2D weave/gradient RMS energy */
    double  skin_mask_frac;         /* Fraction [0,1] of pixels with w_skin > 0.5 */
    double  halo_overshoot_p90;     /* 90th-percentile local edge overshoot amplitude in Oklab L* */
    double  clip_hi_frac;           /* Fraction [0,1] of pixels with max(R,G,B) >= 0.998f */
    int32_t esf_edge_count;         /* Valid ESF profiles measured */
} FditOpticalRubric;

FDIT_API void fdit_optical_v4_default_config(FditOpticalV4Config* cfg, int32_t preset);

/* Exact workspace bytes required by fdit_resize_mks2021_linear_f32 (0 on invalid dims). */
FDIT_API size_t fdit_resize_mks2021_ws_bytes(int32_t in_w, int32_t in_h, int32_t out_w, int32_t out_h);

/* Linear-light Magic Kernel Sharp 2021 ({-1,+6,-35,+204,-35,+6,-1}/144) separable GPU resampler
 * with OOB border folding and local 3x3 [min, max] anti-ringing guard. CUDA-Graph capture-safe when
 * d_ws != NULL. d_ws must be 16-byte aligned when non-NULL; image pointers must be 4-byte aligned.
 * Rejects single-pass downscale ratio > 64x (in > 64 * out) with FDIT_OPT_ERR_ARG.
 * d_in_rgb_f32: [in_h, in_w, 3] device linear FP32; d_out_rgb_f32: [out_h, out_w, 3] device linear FP32. */
FDIT_API int32_t fdit_resize_mks2021_linear_f32(
    const float* d_in_rgb_f32,
    int32_t in_w,
    int32_t in_h,
    float* d_out_rgb_f32,
    int32_t out_w,
    int32_t out_h,
    float ar_strength,
    float ar_overshoot,
    void* d_ws,
    size_t ws_bytes,
    cudaStream_t stream);

/* Exact workspace bytes required by fdit_darkroom_optical_v4_f32 (0 on invalid dims). */
FDIT_API size_t fdit_darkroom_optical_v4_ws_bytes(
    int32_t in_w,
    int32_t in_h,
    int32_t out_w,
    int32_t out_h);

/* Native CUDA V3 (in==out) + V4.1 (in!=out, e.g. 1.4x -> 1.0x supersample) optical restoration chain.
 * All image buffers are 4-byte aligned contiguous device FP32 HWC [H, W, 3].
 * d_optional_ref_rgb_f32 may be NULL (when non-NULL, provides low-freq Oklab chroma lock anchor).
 * d_ws must be 16-byte aligned when non-NULL (returns FDIT_OPT_ERR_ARG otherwise). Pass NULL to
 * auto-allocate transient GPU scratch, or a pre-allocated workspace of size
 * fdit_darkroom_optical_v4_ws_bytes() for zero-allocation CUDA-Graph capture safety.
 * Rejects single-pass downscale ratio > 64x and invalid/NaN FditFaceRoi entries (requires finite
 * coords/weight, x1 > x0, y1 > y0, 0 <= weight <= 1) with FDIT_OPT_ERR_ARG.
 * Note: when skin_mode == FDIT_SKIN_FACE_ROI with num_face_rois > 0, ROI structs are copied via
 * cudaMemcpyAsync into workspace (keep host array alive until stream completes). */
FDIT_API int32_t fdit_darkroom_optical_v4_f32(
    const float* d_in_rgb_f32,
    int32_t in_w,
    int32_t in_h,
    const float* d_optional_ref_rgb_f32,
    int32_t ref_w,
    int32_t ref_h,
    float* d_out_rgb_f32,
    int32_t out_w,
    int32_t out_h,
    const FditOpticalV4Config* cfg,
    void* d_ws,
    size_t ws_bytes,
    cudaStream_t stream);

/* Upgraded Objective Optical Quality Rubric evaluated on host FP32 RGB HWC [height, width, 3].
 * input_is_srgb: 1 if input is sRGB [0,1], 0 if linear RGB [0,1].
 * roi_xyxy: optional [x0, y0, x1, y1] pixel sub-box (NULL evaluates full image).
 * skin_mode / face_rois / num_face_rois: select skin mask definition for skin_mask_frac.
 * Guaranteed finite on all-zero, all-one, and NaN/Inf-injected inputs. */
FDIT_API int32_t fdit_optical_rubric_eval_rgb_f32(
    const float* host_rgb_f32,
    int32_t width,
    int32_t height,
    int32_t input_is_srgb,
    const int32_t roi_xyxy[4],
    int32_t skin_mode,
    const FditFaceRoi* face_rois,
    int32_t num_face_rois,
    FditOpticalRubric* out_rubric);

/* ============================================================================
 * Wave FD-W13b: AutoLumNet (arXiv:2608.19860) Monotone Optimal Transport Tone Curve
 *     + Bounded Local Residual -- zero-dep, pure-CUDA, single-pass 26MP operator.
 * Interleaved HWC RGB f32 [H*W*3]; supports exact in-place aliasing (d_in == d_out);
 * partial pointer overlap and 4-byte misalignment are rejected with -2.
 * 0 B workspace; CUDA-Graph capture-safe; STACK:0 LOCAL:0 across sm_80/86/89/120
 * (fixed __shared__ float[260] knot + tangent staging).
 * ============================================================================ */

typedef struct FditOtToneCurveConfig {
    int32_t num_knots;       /* K in [4, 256] (default 16) */
    float   eps_density;     /* positive floor eps > 0 (default 1e-3f) */
    float   eps_ratio;       /* luminance ratio floor eps0 > 0 (default 1e-4f) */
    float   residual_bound;  /* rho >= 0 clamp on optional local residual r(p) (default 0.15f) */
    int32_t interp_mode;     /* 0 = piecewise-linear, 1 = monotone Fritsch-Carlson PCHIP */
    int32_t color_mode;      /* 0 = Rec.709 luminance ratio, 1 = Oklab L* + gamut-safe chroma */
    int32_t input_is_linear; /* 1 = linear RGB, 0 = sRGB */
    float   strength;        /* [0, 1] dry/wet blend (default 1.0f) */
} FditOtToneCurveConfig;

/* Fills out_cfg with documented defaults (K=16, eps=1e-3f, eps0=1e-4f, rho=0.15f,
 * PCHIP interp, Rec.709 color mode, sRGB input domain, strength=1.0f). NULL-safe. */
FDIT_API void fdit_ot_tone_curve_default_config(FditOtToneCurveConfig* out_cfg);

/* Builds the monotone OT knot partition from per-interval logits using FP64 numerically
 * stable softplus log1p(exp(-|x|)) + max(x,0) + eps_density and normalized prefix sums
 * yielding 0 = c_0 < c_1 < ... < c_K = 1 (strictly increasing in f32). Fail-closed:
 * -1 on NULL arguments, -2 on out-of-range num_knots / non-finite or non-positive inputs. */
FDIT_API int32_t fdit_ot_tone_curve_build_knots_f32(
    const float* logits_k, int32_t num_knots, float eps_density, float* out_knots_kp1);

/* Single-pass tone-curve grading of an interleaved HWC RGB f32 image. d_knots_kp1 must
 * hold cfg->num_knots + 1 device floats produced by fdit_ot_tone_curve_build_knots_f32.
 * d_local_residual_hw (optional, res_w x res_h) is bilinearly sampled at half-pixel
 * centers and clamped to +/- cfg->residual_bound; d_skin_protect_hw (optional, H x W)
 * attenuates the effect weight per pixel. Returns 0 on success, -2 on any invalid
 * argument / cfg field / misalignment / partial overlap / launch failure. */
FDIT_API int32_t fdit_ot_tone_curve_rgb_f32(
    const float* d_in_rgb_f32,
    float* d_out_rgb_f32,
    int32_t width,
    int32_t height,
    const float* d_knots_kp1,
    const float* d_local_residual_hw,
    int32_t res_w,
    int32_t res_h,
    const float* d_skin_protect_hw,
    const FditOtToneCurveConfig* cfg,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_OPTICAL_V4_H */
