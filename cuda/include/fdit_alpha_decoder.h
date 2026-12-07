#ifndef FERRITE_DIT_ALPHA_DECODER_H
#define FERRITE_DIT_ALPHA_DECODER_H

/*
 * Ferrite-DiT Phase E1 / FM-36 E1-c — Native C++/CUDA AlphaAnything RGBA Decoder (FP16 NHWC
 * Tensor Core) & Production Hair-Level Matting / Foreground Color Unmixing.
 *
 * Implements:
 *   1. WLuLi/AlphaAnything (arXiv:2610.32413) BlockTriangularAlphaDecoder (163-tensor
 *      alpha_decoder.safetensors, zero cuDNN / zero Python!) using FP16 NHWC Tensor Cores
 *      (cuBLASLt CUBLAS_COMPUTE_32F + cached algo plans + persistent scratch arena).
 *      IMPORTANT: AlphaAnything MUST be paired with the matching t2rgba/i2rgba transformer LoRA;
 *      feeding an opaque base-model latent produces a solid white matte (mean(alpha) > 0.995)!
 *   2. Fast Multi-Level Foreground Estimation (Germer et al. 2020, arXiv:2006.14970 — exact
 *      variational F/B solver for I = alpha*F + (1-alpha)*B in linear light via coarse-to-fine
 *      Red-Black Gauss-Seidel pyramid, infinite reach, zero halo, preserves translucency!).
 *   3. Fast Color Guided Filter (He et al. 2013) exact 3x3 RGB covariance alpha edge refiner.
 *   4. Standalone GPU RGBA utilities (premul, unpremul, upgraded MLFE defringe, checkerboard,
 *      straight-alpha RGBA8/RGBA16 packers).
 *
 * Portable C11 / C++17 header matching ferrite_dit_api.h FDIT_API visibility macro.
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

typedef struct fdit_alpha_decoder fdit_alpha_decoder_t;

typedef struct FditAlphaDecoderInfo {
    int32_t stage_channels[5];    /* [mid, up0, up1, up2, up3], e.g. {256, 256, 192, 128, 96} */
    int32_t rgb_conv_in_ch;       /* 512 */
    int32_t injection_rank;       /* 64 */
    int32_t res_blocks_per_stage; /* 2 */
    int32_t head_channels;        /* 128 */
    int32_t attention_heads;      /* 8 */
    int32_t num_tensors_loaded;   /* 163 */
    float   injection_alpha;      /* default 64.0f (scaling = injection_alpha / injection_rank) */
    float   stage_gates[5];       /* learned scalar injection_gate per stage */
    size_t  weights_vram_bytes;   /* FP16 NHWC weights + FP32 norm/bias bytes */
    double  load_ms;
    double  decode_ms;
} FditAlphaDecoderInfo;

/* 15 read-only NCHW FP32 intermediate feature taps from FLUX.2 RGB VAE decoder (B=1).
 * base_h = H_out / 8, base_w = W_out / 8 (unpatchified FLUX.2 latent spatial dimensions!). */
typedef struct FditAlphaVaeTaps {
    const float* rgb_conv_in;     /* [512, base_h,     base_w    ] */
    const float* rgb_mid[2];      /* [512, base_h,     base_w    ] after mid.resnets[0, 1] */
    const float* rgb_up0[3];      /* [512, base_h,     base_w    ] after up_blocks[0].resnets[0..2] */
    const float* rgb_up1[3];      /* [512, base_h * 2, base_w * 2] after up_blocks[1].resnets[0..2] */
    const float* rgb_up2[3];      /* [256, base_h * 4, base_w * 4] after up_blocks[2].resnets[0..2] */
    const float* rgb_up3[3];      /* [128, base_h * 8, base_w * 8] after up_blocks[3].resnets[0..2] */
    int32_t      taps_are_device; /* 0 = host FP32 pointers, != 0 = CUDA device FP32 pointers */
} FditAlphaVaeTaps;

/* Load WLuLi/AlphaAnything alpha_decoder.safetensors (flux2_klein_base_9b_{t2,i2}rgba).
 *   - Weights are converted to FP16 NHWC at load time (~23.7 MiB VRAM; 2x smaller & ~15x faster!).
 *   - injection_alpha: pass <= 0.0f to default to injection_rank (scaling = 1.0).
 *   - attention_heads: pass <= 0 to default to 8.
 * Returns 0 on success, negative error code on failure. */
FDIT_API int32_t fdit_alpha_decoder_create(
    const char* safetensors_path,
    float injection_alpha,
    int32_t attention_heads,
    fdit_alpha_decoder_t** out_dec);

FDIT_API int32_t fdit_alpha_decoder_get_info(
    const fdit_alpha_decoder_t* dec,
    FditAlphaDecoderInfo* out_info);

/* Run BlockTriangularAlphaDecoder from 15 RGB VAE decoder feature taps (FP16 NHWC Tensor Cores
 * with FP32 accumulate, cached cuBLASLt plans, persistent scratch arena, zero cuDNN!).
 * Produces [base_h * 8, base_w * 8] FP32 physical alpha in [0, 1] via Endpoint-Aware mapping
 * sin^2((pi/2) * clamp((score + 1) / 2, 0, 1)). Either out_alpha_f32 or out_score_f32 may be NULL
 * (at least one must be non-NULL).
 * NOTE: Requires latent produced with matching t2rgba/i2rgba transformer LoRA!
 * THREAD SAFETY: Single-threaded per fdit_alpha_decoder_t handle (reuses the persistent scratch
 * arena and updates cached cuBLASLt descriptor bias pointers). Use distinct handles for
 * concurrent calls across threads or streams. */
FDIT_API int32_t fdit_alpha_decoder_run_from_taps_f32(
    fdit_alpha_decoder_t* dec,
    const FditAlphaVaeTaps* taps,
    int32_t base_h,
    int32_t base_w,
    float* out_alpha_f32,
    float* out_score_f32,
    int32_t out_is_device,
    cudaStream_t stream);

/* Standalone GPU Endpoint-Aware score -> physical alpha [0, 1] (safe in-place). */
FDIT_API int32_t fdit_alpha_decoder_ea_score_to_alpha_f32(
    const float* score_f32,
    float* alpha_f32,
    int64_t n,
    cudaStream_t stream);

FDIT_API void fdit_alpha_decoder_destroy(fdit_alpha_decoder_t* dec);

/* ---- FM-36 E1-c: Germer 2020 Multi-Level Foreground Estimation & Guided Alpha Refine ---- */

typedef struct FditForegroundMlConfig {
    int32_t input_is_srgb;    /* 1 = decode sRGB->linear before solving & re-encode sRGB (default 1); 0 = linear */
    float   reg_eps;          /* Base smoothness epsilon > 0 (default 1e-5f; Germer 2020 Eq. 7) */
    float   grad_weight;      /* Alpha-gradient smoothness weight >= 0 (default 1.0f) */
    float   solid_thresh;     /* Pixels with alpha >= solid_thresh keep 0-ULP input RGB (default 0.999f) */
    int32_t n_small_iters;    /* RB-GS sweeps when max(w,h) <= small_size (default 16, [1..64]) */
    int32_t n_big_iters;      /* RB-GS sweeps when max(w,h) >  small_size (default 2,  [1..32]) */
    int32_t small_size;       /* Persistent 1-CTA SMEM / small-level dim cap (default 32, [4..256]) */
    float   sor_omega;        /* Relaxation factor in [0.5, 1.5] (default 1.0f = exact RB-GS) */
} FditForegroundMlConfig;

/* Fill FditForegroundMlConfig with calibrated Germer 2020 defaults. */
FDIT_API void fdit_alpha_foreground_ml_default_config(FditForegroundMlConfig* cfg);

/* Return required 16-byte-aligned device workspace bytes for fdit_alpha_estimate_foreground_ml_f16
 * (0 on invalid dimensions or overflow). */
FDIT_API size_t fdit_alpha_estimate_foreground_ml_ws_bytes(int32_t width, int32_t height);

/* Exact Germer et al. 2020 (arXiv:2006.14970) Fast Multi-Level Foreground Estimation (MLFE).
 * Solves min_{F,B in [0,1]^3} ||alpha*F + (1-alpha)*B - I||^2 + sum w_ij (||dF||^2 + ||dB||^2)
 * with w_ij = reg_eps + grad_weight * |alpha_i - alpha_j| via cancellation-free closed-form 2x2
 * Red-Black Gauss-Seidel coarse-to-fine pyramid (infinite reach, preserves translucency/glass!).
 *   - rgba_in_f16:        device straight RGBA [H, W, 4] FP16 (I = composited photo RGB, alpha = matte).
 *   - rgba_out_f16:       device straight RGBA [H, W, 4] FP16 (unmixed F + 0-ULP original alpha).
 *                         Safe in-place when rgba_in_f16 == rgba_out_f16!
 *   - out_bg_rgb_f16_opt: optional device RGB [H, W, 3] FP16 receiving estimated background B (or NULL).
 *   - cfg_opt:            optional config (NULL uses calibrated Germer 2020 linear-light defaults).
 *   - d_ws_opt / ws_bytes: optional 16-B aligned device workspace (NULL auto-allocs & frees on exit;
 *                         supply pre-allocated d_ws_opt for zero-malloc async / CUDA-Graph capture!).
 * Returns 0 on success, negative error code on invalid args / overlap / OOM / CUDA error. */
FDIT_API int32_t fdit_alpha_estimate_foreground_ml_f16(
    const void* rgba_in_f16,
    void* rgba_out_f16,
    void* out_bg_rgb_f16_opt,
    int32_t width,
    int32_t height,
    const FditForegroundMlConfig* cfg_opt,
    void* d_ws_opt,
    size_t ws_bytes,
    cudaStream_t stream);

/* Return required 16-byte-aligned device workspace bytes for fdit_alpha_guided_refine_f32
 * (0 on invalid dimensions or overflow). */
FDIT_API size_t fdit_alpha_guided_refine_ws_bytes(int32_t width, int32_t height);

/* Exact Color Guided Filter (He et al. 2013) alpha edge refinement using 3x3 RGB color covariance
 * and O(1)-per-pixel pure-FP32 TwoSum (~48-bit) separable box filters. Snaps coarse/aliased
 * foreground masks onto fine flyaway hair strands without weights!
 *   - guide_rgb_f16:  device FP16 [H, W, guide_channels] where guide_channels is 3 (RGB) or 4 (RGBA).
 *   - alpha_in_f32:   device FP32 [H, W] input matte in [0, 1].
 *   - alpha_out_f32:  device FP32 [H, W] refined matte in [0, 1] (safe in-place when == alpha_in_f32).
 *   - radius:         box filter radius in [1, 64] (typical 6..16).
 *   - eps:            regularization > 0 (typical 1e-4f..1e-3f; smaller = sharper strand snapping).
 *   - input_is_srgb:  1 = decode guide sRGB->linear before covariance; 0 = use guide as-is.
 *   - d_ws_opt / ws_bytes: optional 16-B aligned device workspace (NULL auto-allocs & frees on exit). */
FDIT_API int32_t fdit_alpha_guided_refine_f32(
    const void* guide_rgb_f16,
    const float* alpha_in_f32,
    float* alpha_out_f32,
    int32_t width,
    int32_t height,
    int32_t guide_channels,
    int32_t radius,
    float eps,
    int32_t input_is_srgb,
    void* d_ws_opt,
    size_t ws_bytes,
    cudaStream_t stream);

/* ---- Native GPU RGBA Post-Processing & Straight-Alpha Export Utilities ---- */

/* Straight RGB+A (when alpha_f32_opt != NULL: in is [H,W,3] FP16) OR straight RGBA
 * (when alpha_f32_opt == NULL: in is [H,W,4] FP16) -> premultiplied RGBA [H,W,4] FP16. */
FDIT_API int32_t fdit_alpha_premultiply_f16(
    const void* in_f16,
    const float* alpha_f32_opt,
    void* out_rgba_f16,
    int32_t width,
    int32_t height,
    cudaStream_t stream);

/* Premultiplied RGBA [H,W,4] FP16 -> straight-alpha RGBA [H,W,4] FP16 (safe when alpha <= eps). */
FDIT_API int32_t fdit_alpha_unpremultiply_f16(
    const void* premul_rgba_f16,
    void* out_rgba_f16,
    int32_t width,
    int32_t height,
    float eps,
    cudaStream_t stream);

/* Edge-halo defringe for wispy hair / fur / translucent glass cutouts (straight RGBA [H,W,4] FP16).
 * [FM-36 E1-c] Upgraded to Germer 2020 Multi-Level Foreground Estimation (exact I = a*F + (1-a)*B
 * unmixing across infinite pyramid reach, zero 71% halo retention!). Pure-black mask-overhang
 * fringe pixels (I == 0 while 0 < alpha < alpha_thresh) cleanly extrapolate foreground color.
 * Pixels with alpha >= alpha_thresh AND all alpha bits stay 0-ULP bit-exact!
 * Note: Assumes linear RGB (matches existing API contract; for sRGB input or explicit B output,
 * call fdit_alpha_estimate_foreground_ml_f16 with input_is_srgb=1). Supports safe in-place. */
FDIT_API int32_t fdit_alpha_defringe_f16(
    const void* rgba_in_f16,
    void* rgba_out_f16,
    int32_t width,
    int32_t height,
    float alpha_thresh,
    int32_t iterations,
    cudaStream_t stream);

/* Composite RGBA [H,W,4] FP16 over a studio checkerboard -> RGB [H,W,3] FP16. */
FDIT_API int32_t fdit_alpha_checkerboard_f16(
    const void* rgba_f16,
    void* out_rgb_f16,
    int32_t width,
    int32_t height,
    int32_t tile_px,
    float color0,
    float color1,
    int32_t is_premul,
    cudaStream_t stream);

/* Pack RGBA [H,W,4] FP16 -> straight-alpha RGBA8 [H,W,4] uint8 (PNG-8 ready). */
FDIT_API int32_t fdit_alpha_pack_rgba8_from_f16(
    const void* rgba_f16,
    uint8_t* out_rgba8,
    int32_t width,
    int32_t height,
    int32_t apply_srgb,
    int32_t is_premul,
    cudaStream_t stream);

/* Pack RGBA [H,W,4] FP16 -> straight-alpha RGBA16 [H,W,4] uint16 [0..65535] (PNG-16/TIFF-16). */
FDIT_API int32_t fdit_alpha_pack_rgba16_from_f16(
    const void* rgba_f16,
    uint16_t* out_rgba16,
    int32_t width,
    int32_t height,
    int32_t is_premul,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FERRITE_DIT_ALPHA_DECODER_H */
