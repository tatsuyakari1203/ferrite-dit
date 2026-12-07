#ifndef FERRITE_DIT_ALPHA_DECODER_H
#define FERRITE_DIT_ALPHA_DECODER_H

/*
 * Ferrite-DiT Phase E1 — Native C++/CUDA AlphaAnything RGBA Decoder & Alpha Post-Processing.
 *
 * Implements the exact WLuLi/AlphaAnything (arXiv:2610.32413) BlockTriangularAlphaDecoder
 * (163-tensor alpha_decoder.safetensors, 47.45 MB F32, zero cuDNN / zero Python!) using
 * strictly one-way read-only RGB feature taps from the FLUX.2 VAE decoder, plus standalone
 * GPU RGBA post-processing utilities (premultiply, unpremultiply, edge-halo defringe,
 * studio checkerboard preview, straight-alpha 8-bit/16-bit PNG/EXR compat packers).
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
    size_t  weights_vram_bytes;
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

/* Run exact BlockTriangularAlphaDecoder from 15 RGB VAE decoder feature taps (cuBLASLt FP32,
 * zero cuDNN!). Produces [base_h * 8, base_w * 8] FP32 physical alpha in [0, 1] via Endpoint-Aware
 * mapping sin^2((pi/2) * clamp((score + 1) / 2, 0, 1)). Either out_alpha_f32 or out_score_f32
 * may be NULL (at least one must be non-NULL). */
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
 * Iteratively propagates clean foreground RGB from solid interior pixels (alpha >= alpha_thresh)
 * outward into fringe pixels (alpha < alpha_thresh). Solid pixels AND all alpha values stay
 * 0-ULP bit-exact! Supports safe in-place (rgba_in_f16 == rgba_out_f16). */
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
