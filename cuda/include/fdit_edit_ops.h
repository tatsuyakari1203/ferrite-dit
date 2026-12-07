#ifndef FERRITE_DIT_EDIT_OPS_H
#define FERRITE_DIT_EDIT_OPS_H

/*
 * Ferrite-DiT Phase E1 / E1-v2 — Native C++/CUDA Photographic Outpaint, Inpaint ROI,
 * FLUX.3 image_cond Reference Conditioning & 5-Stage Seamless Optical Composer.
 *
 * Portable C11 / C++17 header compatible with MSVC (/W4, DLL import/export), GCC, and Clang.
 * Image layout: packed HWC FP16 (__half / uint16_t) [H, W, 3] RGB; masks: [H, W] FP32 in [0, 1].
 * Guarantees:
 *   - Strict 0-ULP bit-exact pixel lock (out == base) wherever mask <= 0.0f.
 *   - NaN / +/-Inf safe (preserves HDR linear RGB up to FP16 finite max 65504.0).
 *   - Zero VRAM leaks (optional caller scratch for zero-alloc graph replay, or RAII temp alloc).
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

struct FditFlux3Engine;

/* ---- Outpaint canvas pad modes ---- */
#define FDIT_OUTPAINT_PAD_MIRROR_BLUR  0  /* Reflected mirror border + distance-ramped blur */
#define FDIT_OUTPAINT_PAD_SOLID        1  /* Flat custom color fill (solid_r/g/b) */
#define FDIT_OUTPAINT_PAD_EDGE_HOLD    2  /* Replicated border clamp + distance-ramped blur */
#define FDIT_OUTPAINT_PAD_GRAY_808080  3  /* Canonical flat #808080 (128/255) for FLUX.3 outpaint LoRA */
#define FDIT_OUTPAINT_PAD_HARMONIC     4  /* GPU Multigrid inward-Laplace Dirichlet fill (zero mirror doubles) */

/* ---- Seamless optical composer blend modes ---- */
#define FDIT_EDIT_BLEND_MULTIBAND      0  /* Mode A: frequency-decoupled linear-light multi-band pyramid */
#define FDIT_EDIT_BLEND_POISSON        1  /* Mode B: 4-level V-cycle Multigrid RB-GS SOR Screened Poisson */

typedef struct FditEditRoi {
    int32_t has_mask;        /* 1 if any finite mask pixel >= threshold, else 0 */
    int32_t crop_x;          /* Inclusive crop origin X in source image [0, img_w) */
    int32_t crop_y;          /* Inclusive crop origin Y in source image [0, img_h) */
    int32_t crop_w;          /* Crop width in source pixels (aligned to align_px when possible) */
    int32_t crop_h;          /* Crop height in source pixels (aligned to align_px when possible) */
    int32_t work_w;          /* Target DiT/VAE working width (multiple of align_px) */
    int32_t work_h;          /* Target DiT/VAE working height (multiple of align_px) */
    int32_t mask_x0;         /* Tight raw mask bounding box [mask_x0, mask_x1) */
    int32_t mask_y0;         /* Tight raw mask bounding box [mask_y0, mask_y1) */
    int32_t mask_x1;
    int32_t mask_y1;
    float   scale_x;         /* work_w / crop_w */
    float   scale_y;         /* work_h / crop_h */
} FditEditRoi;

typedef struct FditEditComposeConfig {
    int32_t  blend_mode;          /* FDIT_EDIT_BLEND_MULTIBAND (0) or FDIT_EDIT_BLEND_POISSON (1) */
    int32_t  input_is_srgb;       /* 1 = sRGB [0,1] -> linear RGB (default 1), 0 = already linear */
    int32_t  enable_color_match;  /* Stage 1: spatially-varying Oklab gain+offset match (default 1) */
    int32_t  color_ring_px;       /* Outer reference ring width in [8, 96] px (default 32) */
    float    color_decay_px;      /* Interior exponential decay length in px (default 256.0f; <=0 = global) */
    float    color_gain_min;      /* Oklab L gain clamp lower bound (default 0.70f) */
    float    color_gain_max;      /* Oklab L gain clamp upper bound (default 1.45f) */
    int32_t  enable_dp_seam;      /* Stage 2: minimum-error optimal seam inside collar (default 1) */
    int32_t  seam_band_px;        /* DP search band width inside collar (default 24, max 64) */
    float    seam_grad_weight;    /* Gradient-difference cost penalty weight (default 2.0f) */
    float    hf_feather_px;       /* Mode A HF (l=0,1) feather width in px (default 6.0f) */
    float    mf_feather_px;       /* Mode A mid (l=2,3) feather width in px (default 18.0f) */
    float    lf_feather_px;       /* Mode A LF (l>=4) feather width in px (default 64.0f) */
    int32_t  num_levels;          /* Pyramid levels (0 = auto 5..7) */
    float    poisson_gamma_max;   /* Mode B screening strength in deep interior (default 0.015f) */
    int32_t  poisson_vcycles;     /* Mode B V-cycle count [1..4] (default 2) */
    int32_t  poisson_mixed_grad;  /* Mode B: 1 = mixed Perez gradient, 0 = edit gradient (default 0) */
    int32_t  enable_grain_match;  /* Stage 4: HH1 MAD flat-patch sensor noise matching (default 1) */
    float    grain_flat_grad_thr; /* Flat-patch gradient threshold in [0.005, 0.2] (default 0.025f) */
    uint32_t grain_seed;          /* Deterministic Philox grain seed (default 101u) */
    int32_t  pad_l;               /* Optional explicit outpaint left pad (-1 = auto-detect) */
    int32_t  pad_r;               /* Optional explicit outpaint right pad (-1 = auto-detect) */
    int32_t  pad_t;               /* Optional explicit outpaint top pad (-1 = auto-detect) */
    int32_t  pad_b;               /* Optional explicit outpaint bottom pad (-1 = auto-detect) */
} FditEditComposeConfig;

typedef struct FditEditSeamMetrics {
    float    sgr;                 /* Seam Gradient Ratio: mean |grad| near seam / ref ring */
    float    delta_e_mean;        /* Mean 100*||delta Oklab|| across inner vs outer 4..20px strips */
    float    delta_e_p90;         /* 90th-percentile local 100*||delta Oklab|| along boundary */
    float    hf_ratio;            /* Inner / outer HH1 MAD flat-patch noise ratio */
    float    eac_cos;             /* Edge-Angle Continuity cosine on strong edges near seam */
    float    ncc_mirror;          /* Max reflected-border NCC on outpaint strips (0 if N/A) */
    float    color_gain_l;        /* Applied Stage-1 global Oklab L gain (1.0 if disabled) */
    float    color_shift_l;       /* Applied Stage-1 global Oklab L offset (0.0 if disabled) */
    float    color_shift_a;       /* Applied Stage-1 global Oklab a offset */
    float    color_shift_b;       /* Applied Stage-1 global Oklab b offset */
    float    grain_added_sigma;   /* Added Stage-4 linear-light sensor noise sigma */
    uint64_t zero_ulp_diffs;      /* Untouched pixel uint16 diffs where mask <= 0.0f (must be 0) */
} FditEditSeamMetrics;

/* ---- Phase E1-v2a: Native FLUX.3 multi-reference image_cond API ---- */

/* Returns 1 if engine is FLUX.3 with loaded image_cond weights, else 0. */
FDIT_API int32_t fdit_flux3_has_image_cond(const struct FditFlux3Engine* engine);

/* Set 1..64 reference latents ([1, 128, ref_h[i], ref_w[i]] BF16, channel-first contiguous)
 * for native FLUX.3 image_cond conditioning (joint [image, image_cond, txt] with 4D RoPE
 * l = -1 - i; early 5x image_cond blocks cached once on Base and re-modulated per step on
 * Distilled flow_map checkpoints!). Pass num_refs == 0 to clear. Returns 0 on success. */
FDIT_API int32_t fdit_flux3_set_ref_latents(
    struct FditFlux3Engine* engine,
    const void* const* ref_latents_bf16,
    const int32_t* ref_h,
    const int32_t* ref_w,
    int32_t num_refs,
    int32_t is_device_ptr,
    cudaStream_t stream);

/* Clear active FLUX.3 image_cond reference latents and release reference VRAM. Safe on NULL. */
FDIT_API void fdit_flux3_clear_ref_latents(struct FditFlux3Engine* engine);

/* ---- Phase E1 Core ROI, Pad, Feather & Laplacian Blend API ---- */

/* Pure-CPU deterministic Crop-to-Mask ROI planner (NaN-safe, handles empty/tiny/edge/full masks).
 *   - mask_threshold: typically 0.05f (pass <= 0 for 1e-4f).
 *   - target_res: working side length sqrt(work_w*work_h) (pass <= 0 for 1024).
 *   - context_margin: fraction of max(bbox_w, bbox_h) padded on each side (pass < 0 for auto
 *     E1-v2 mode: 0.75f margin, >= 512px min side clamped to image, full-frame fallback when
 *     active mask > 35% of image area!).
 *   - align_px: spatial alignment stride (pass <= 0 for 16, FLUX.2/3 VAE stride).
 * Returns 0 on success (including empty mask where out_roi->has_mask == 0), negative on error. */
FDIT_API int32_t fdit_edit_plan_inpaint_roi(
    int32_t img_w,
    int32_t img_h,
    const float* mask_host_f32,
    float mask_threshold,
    int32_t target_res,
    float context_margin,
    int32_t align_px,
    FditEditRoi* out_roi);

/* GPU crop + bilinear/box-filtered resize on packed HWC FP16 (channels in {1, 3, 4}). */
FDIT_API int32_t fdit_edit_crop_resize_f16(
    const void* src_f16,
    int32_t src_w,
    int32_t src_h,
    int32_t channels,
    int32_t crop_x,
    int32_t crop_y,
    int32_t crop_w,
    int32_t crop_h,
    void* dst_f16,
    int32_t dst_w,
    int32_t dst_h,
    cudaStream_t stream);

/* GPU 1-click mask morphological dilation + separable Gaussian feather ([H, W] F32 in [0, 1]).
 * Supports safe in-place (mask_in_f32 == mask_out_f32). */
FDIT_API int32_t fdit_edit_feather_mask_f32(
    const float* mask_in_f32,
    float* mask_out_f32,
    int32_t width,
    int32_t height,
    int32_t dilate_px,
    float feather_px,
    cudaStream_t stream);

/* GPU Outpaint / Expand canvas initializer + smooth raised-cosine feathered mask generator.
 *   - dst_rgb_f16:  [(src_h+pad_t+pad_b), (src_w+pad_l+pad_r), 3] HWC FP16 (device).
 *   - dst_mask_f32: [(src_h+pad_t+pad_b), (src_w+pad_l+pad_r)] F32 (device, nullable).
 *   - pad_mode: FDIT_OUTPAINT_PAD_{MIRROR_BLUR, SOLID, EDGE_HOLD, GRAY_808080, HARMONIC}.
 *   - Strictly preserves src_rgb_f16 bits (0-ULP) inside the interior rectangle.
 *   - Feather ramp is applied ONLY along edges with pad_* > 0 (unpadded edges stay 0.0f!).
 *   - blur_radius_px: smooth distance-ramped Gaussian blur radius for MIRROR_BLUR / EDGE_HOLD
 *     (<= 0 -> 16.0f; ignored for SOLID, GRAY_808080, HARMONIC). */
FDIT_API int32_t fdit_edit_prepare_outpaint_f16(
    const void* src_rgb_f16,
    int32_t src_w,
    int32_t src_h,
    int32_t pad_l,
    int32_t pad_r,
    int32_t pad_t,
    int32_t pad_b,
    int32_t pad_mode,
    float solid_r,
    float solid_g,
    float solid_b,
    float feather_px,
    float blur_radius_px,
    void* dst_rgb_f16,
    float* dst_mask_f32,
    cudaStream_t stream);

/* Exact device scratch bytes needed by fdit_edit_laplacian_blend_f16 for zero-alloc execution.
 * Pass num_levels <= 0 for auto selection (5..7 based on min(width, height)). Returns 0 on error. */
FDIT_API size_t fdit_edit_laplacian_scratch_bytes(
    int32_t width,
    int32_t height,
    int32_t num_levels);

/* Native CUDA Multi-Band Burt-Adelson Laplacian Pyramid Blend (5-7 levels, [H, W, 3] HWC FP16).
 *   - Guarantees strict 0-ULP bit-exact pixel lock (out == base) wherever mask_f32 <= 0.0f!
 *   - scratch_dev may be NULL (auto-allocates and frees before return with 0 B VRAM leak).
 *   - Safe for in-place out_rgb_f16 == base_rgb_f16. */
FDIT_API int32_t fdit_edit_laplacian_blend_f16(
    const void* base_rgb_f16,
    const void* edit_rgb_f16,
    const float* mask_f32,
    void* out_rgb_f16,
    int32_t width,
    int32_t height,
    int32_t num_levels,
    void* scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream);

/* Convenience ROI paste-back: resizes edited_work_f16 [roi.work_h, roi.work_w, 3] ->
 * [roi.crop_h, roi.crop_w, 3] and runs seamless Laplacian pyramid blend onto base_rgb_f16
 * [img_h, img_w, 3], locking EVERY pixel outside the crop AND every pixel with mask <= 0.0f
 * 0-ULP bit-exact! Safe for out_rgb_f16 == base_rgb_f16. */
FDIT_API int32_t fdit_edit_paste_roi_blend_f16(
    const void* base_rgb_f16,
    const void* edited_work_f16,
    const float* full_mask_f32,
    void* out_rgb_f16,
    int32_t img_w,
    int32_t img_h,
    const FditEditRoi* roi,
    int32_t num_levels,
    cudaStream_t stream);

/* ---- Phase E1-v2b: 5-Stage Seamless Optical Composer, Soft Inpaint Step & Rubric ---- */

/* Populate default production configuration for fdit_edit_compose_seamless_f16. */
FDIT_API void fdit_edit_compose_default_config(FditEditComposeConfig* out_cfg);

/* Exact 256-byte-aligned device scratch bytes needed by fdit_edit_compose_seamless_f16.
 * cfg may be NULL (uses default config). Returns 0 on invalid dimensions. */
FDIT_API size_t fdit_edit_compose_scratch_bytes(
    int32_t width,
    int32_t height,
    const FditEditComposeConfig* cfg);

/* 5-Stage Native CUDA Seamless Optical Composer (< 3 ms @ 1536x1024):
 *   Stage 1: Spatially-varying Oklab outer-ring gain+offset matching (with adjacent-strip fallback).
 *   Stage 2: Minimum-error Viterbi DP optimal seam inside feather collar (or smooth closed-mask shift).
 *   Stage 3: Linear-RGB Mode A (frequency-decoupled multi-band pyramid + C0 anchor) OR
 *            Mode B (4-level V-cycle Multigrid RB-GS SOR Screened Poisson).
 *   Stage 4: Flat-patch HH1 MAD sensor shot-noise / film-grain matching (Philox Gaussian).
 *   Stage 5: Strict 0-ULP bit-exact copy of base_rgb_f16 wherever mask_f32 <= 0.0f.
 * cfg, scratch_dev, and out_metrics may be NULL. Safe for exact in-place out == base.
 * Zero host sync when scratch_dev != NULL and out_metrics == NULL (CUDA-Graph safe!). */
FDIT_API int32_t fdit_edit_compose_seamless_f16(
    const void* base_rgb_f16,
    const void* edit_rgb_f16,
    const float* mask_f32,
    void* out_rgb_f16,
    int32_t width,
    int32_t height,
    const FditEditComposeConfig* cfg,
    void* scratch_dev,
    size_t scratch_bytes,
    FditEditSeamMetrics* out_metrics,
    cudaStream_t stream);

/* Soft RF-compatible latent inpaint transition step (replaces hard binary DiffDiff threshold
 * `next_sigma > mask` which collapses on T=4 distilled schedules!):
 *   alpha = smooth_cosine(clamp((m^power - (next_sigma - 0.5*w)) / w, 0, 1))
 *   x_known = (1 - next_sigma) * x_src + next_sigma * noise
 *   x_out = (m <= 0) ? x_known : lerp(x_known, x_pred, alpha)
 * Layout: [channels, lat_h, lat_w] contiguous FP32; x_out_bf16 is optional (nullable).
 * Safe for x_out_f32 == x_pred_f32. */
FDIT_API int32_t fdit_edit_soft_inpaint_step_f32_bf16(
    const float* x_pred_f32,
    const float* x_src_f32,
    const float* noise_f32,
    const float* mask_lat_f32,
    float next_sigma,
    float soft_width,
    float power,
    float* x_out_f32,
    void* x_out_bf16,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    cudaStream_t stream);

/* Evaluate objective photographic seam quality metrics (SGR, Oklab deltaE mean/p90, HF ratio,
 * Edge-Angle Continuity cosine, reflected-border NCC, and 0-ULP untouched pixel diff count).
 * Pass pad_* < 0 for auto-detection from mask_f32. Synchronizes stream to populate out_metrics. */
FDIT_API int32_t fdit_edit_eval_seam_metrics_f16(
    const void* base_rgb_f16,
    const void* composed_rgb_f16,
    const float* mask_f32,
    int32_t width,
    int32_t height,
    int32_t input_is_srgb,
    int32_t pad_l,
    int32_t pad_r,
    int32_t pad_t,
    int32_t pad_b,
    FditEditSeamMetrics* out_metrics,
    cudaStream_t stream);

/* ===== FM-36 E1-v2c Slice 2: Attentive Eraser (AAS+SS), arXiv:2412.12974 =====
 * Zero-pollution additive attention-logit biasing on FLUX.2 / FLUX.3 engines.
 * 0 B VRAM & exact 0-ULP bypass when disabled or when the latent mask is all-zero. */

#define FDIT_ERASER_REF_OFF          0  /* ref[0] keys stay neutral (no special tag) */
#define FDIT_ERASER_REF_AUTO_ALIGNED 1  /* tag ref[0] as aligned iff ref0 latent dims == target latent dims */
#define FDIT_ERASER_REF_FORCE_FIRST  2  /* always tag the first ref image tokens as aligned ref[0] */

typedef struct FditAttentiveEraserConfig {
    float    suppress_bias;      /* [0, 80]  AAS logit decrement on FOREGROUND (erased-object) keys for fg queries (default 10.0f; x_t self-keys attenuated to 0.15x when an aligned ref[0] exists) */
    float    activate_bias;      /* [0, 40]  logit increment on BACKGROUND keys for fg queries (default 1.0f) */
    float    ss_scale;           /* [0, 10]  SS temperature divisor: act_bias is scaled by 1/(1+ss_scale) (default 0.15f) */
    float    bg_to_fg_bias;      /* [0, 80]  bg-query -> fg-key decrement (>0 forces full-pass kernel; default 0.0f) */
    float    txt_suppress_bias;  /* [0, 80]  fg-query -> text-key decrement       (default 0.0f) */
    int32_t  suppress_ref;       /* FDIT_ERASER_REF_{OFF,AUTO_ALIGNED,FORCE_FIRST} (default AUTO_ALIGNED) */
    float    mask_threshold;     /* [0, 1]   sanitize threshold: values < thr -> 0; thr > 0 also binarizes fg at >= thr (default 0.0f = hard 0.5 midpoint) */
    float    t_min;              /* inclusive min timestep window (default 0.60f) */
    float    t_max;              /* inclusive max timestep window (default 1.0f) */
    uint64_t layer_mask;         /* 0 = auto: F3 single blocks 4..23;
                                   *   F2 double blocks 2..D-1 + single blocks 0..(3*S/4 - 1) */
    uint64_t early_layer_mask;   /* F3-only early (txt/img_cond/img) block mask (default 0 = off) */
} FditAttentiveEraserConfig;

typedef struct FditAttentiveEraserStats {
    int32_t  enabled;             /* 1 if an eraser mask is bound, else 0 */
    int32_t  active;              /* 1 if set_active(1) toggle is on */
    int32_t  lat_h;               /* bound latent mask height (0 when disabled) */
    int32_t  lat_w;               /* bound latent mask width  (0 when disabled) */
    int32_t  fg_tokens;           /* sanitized foreground token count (0 -> auto 0-ULP bypass) */
    int32_t  applied_steps;       /* forward steps that ran >= 1 eraser-biased attention block */
    int32_t  applied_blocks;      /* total eraser-biased attention block launches since enable */
    int32_t  ref_aligned_last;    /* 1 if the last applied step treated ref[0] as spatially aligned */
    uint64_t effective_mask;      /* resolved tapped block bitmask */
    uint64_t effective_early_mask;/* resolved early block bitmask (F3 only; 0 otherwise) */
    size_t   extra_vram_bytes;    /* exact VRAM for d_eraser_mask (0 B when disabled!) */
} FditAttentiveEraserStats;

/* Populate calibrated production defaults (suppress=10.0, activate=1.0, ss=0.15,
 * bg_to_fg=0.0, txt_suppress=0.0, suppress_ref=AUTO_ALIGNED, threshold=0.0,
 * t in [0.60, 1.0], layer_mask=auto, early_layer_mask=0). When an aligned ref[0]
 * exists, target x_t self-keys get a 0.15x attenuated suppression (ref[0] object
 * keys and ref-less erasure keep the full suppress_bias). Safe on NULL. */
FDIT_API void fdit_eraser_default_config(FditAttentiveEraserConfig* out_cfg);

/* Bind (or rebind) an immutable sanitized latent mask [lat_h*lat_w] f32 on the engine.
 * mask_lat_f32 is host when is_device_ptr == 0, device when != 0.
 * Fail-closed codes: -1 null args, -2 invalid cfg / mask bits / buffer overlap,
 * -7 bad latent dims (also returned by fdit_flux3_forward when a step's latent dims differ
 * from the bound mask), -8 bg_to_fg_bias > 0 with a custom attn callback,
 * -99 allocation/exception. Prior state is preserved on any failure (0 B leaked). */
FDIT_API int32_t fdit_flux3_eraser_enable(
    struct FditFlux3Engine* engine,
    const FditAttentiveEraserConfig* cfg,
    const float* mask_lat_f32,
    int32_t lat_h,
    int32_t lat_w,
    int32_t is_device_ptr,
    cudaStream_t stream);

/* O(1) pause/resume toggle (no reallocation, no re-sanitize). -3 when no mask is bound. */
FDIT_API int32_t fdit_flux3_eraser_set_active(struct FditFlux3Engine* engine, int32_t active);

/* Free all eraser VRAM and reset every counter (exact 0 B afterwards). Safe on NULL. */
FDIT_API void fdit_flux3_eraser_clear(struct FditFlux3Engine* engine);

/* Copy current stats into out_stats. -1 null engine, -2 null out_stats. */
FDIT_API int32_t fdit_flux3_eraser_get_stats(struct FditFlux3Engine* engine, FditAttentiveEraserStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* FERRITE_DIT_EDIT_OPS_H */
