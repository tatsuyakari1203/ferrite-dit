#ifndef FERRITE_DIT_LAYER_STACK_H
#define FERRITE_DIT_LAYER_STACK_H

/*
 * Ferrite-DiT Wave FD-W19b — Pure-CUDA Photoshop/CaptureOne-Grade Non-Destructive
 * Masked Layer Compositor (fdit_layer_stack).
 *
 *   `fdit_layer_composite_rgb_f32`: single-pass, zero-workspace masked layer compositor over two
 *   interleaved HWC FP32 RGB images [H, W, 3] with an optional [H, W] mask and an optional [H, W]
 *   protect map. Ten industry-standard blend modes (normal, multiply, screen, overlay, soft-light
 *   [W3C Pegtop/SVG-style], hard-light, linear-light, color-dodge, OKLab LUMINOSITY preserving the
 *   base a/b chroma with gamut clamp, OKLab COLOR preserving the base L with gamut clamp), dual-split
 *   Blend-If smooth-luma feathering on BOTH the top layer and the underlying layer (Rec.709 sRGB
 *   luminance), continuous mask inversion + gamma feathering, and an exact 0-ULP zero-mask /
 *   protect invariance fast path: whenever protect >= protect_thresh OR the effective weight
 *   w <= 0 (opacity == 0, mask == 0, or Blend-If == 0) the sanitized base RGB triple is copied
 *   bit-for-bit to the destination. Non-finite inputs are sanitized fail-closed (isfinite -> clamp
 *   [0,1], non-finite -> 0.0f) so outputs are always finite. Zero hidden cudaMalloc / cudaMemcpy /
 *   cudaDeviceSynchronize -> 100% CUDA-Graph capture safe; in-place d_dst == d_base is allowed
 *   because the pass is purely pixel-wise.
 *
 * All device pointers must be 4-byte aligned cudaMalloc'd allocations; partial overlap between any
 * two buffers is rejected (-2) while exact full aliasing (d_dst == d_base / d_dst == d_top) is allowed.
 *
 * Portable C11 / C++17 header matching ferrite_dit_api.h FDIT_API visibility macro.
 */
#include <stddef.h>
#include <stdint.h>

/* CUDA runtime types are required for cudaStream_t in the public API. When compiling under
 * nvcc or with the CUDA toolkit on the include path, use the real header; otherwise (host-only
 * C11/C++17 syntax checks without CUDA headers) fall back to the identical opaque handle
 * declaration so the header stays self-contained and portable. */
#if defined(__has_include)
#  if __has_include(<cuda_runtime.h>)
#    include <cuda_runtime.h>
#  else
     typedef struct CUstream_st* cudaStream_t;
#  endif
#else
#  include <cuda_runtime.h>
#endif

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

/* Industry-standard layer blend modes (int32_t-backed). */
enum FditLayerBlendMode {
    FDIT_BLEND_NORMAL       = 0,
    FDIT_BLEND_MULTIPLY     = 1,
    FDIT_BLEND_SCREEN       = 2,
    FDIT_BLEND_OVERLAY      = 3,
    FDIT_BLEND_SOFT_LIGHT   = 4,   /* W3C Pegtop/SVG formula */
    FDIT_BLEND_HARD_LIGHT   = 5,
    FDIT_BLEND_LINEAR_LIGHT = 6,
    FDIT_BLEND_COLOR_DODGE  = 7,
    FDIT_BLEND_LUMINOSITY   = 8,   /* OKLab L-transfer preserving base a,b with gamut clamp */
    FDIT_BLEND_COLOR        = 9    /* OKLab a,b-transfer preserving base L with gamut clamp */
};

/* Layer-composite configuration (pure-C11 POD: sizeof == 64, alignof == 4). */
typedef struct FditLayerCompositeConfig {
    int32_t blend_mode;          /* [0..9] (default 0 = NORMAL) */
    float   opacity;             /* [0.0f, 1.0f] (default 1.0f) */
    int32_t invert_mask;         /* {0, 1} (default 0) */
    float   mask_feather_gamma;  /* [0.25f, 4.0f] (default 1.0f) */
    float   under_blk_lo;        /* Blend-If underlying black split start [0.0, 1.0] (default 0.0f) */
    float   under_blk_hi;        /* Blend-If underlying black split end   [under_blk_lo, 1.0] (default 0.0f) */
    float   under_wht_lo;        /* Blend-If underlying white split start [0.0, 1.0] (default 1.0f) */
    float   under_wht_hi;        /* Blend-If underlying white split end   [under_wht_lo, 1.0] (default 1.0f) */
    float   this_blk_lo;         /* Blend-If top-layer black split start  [0.0, 1.0] (default 0.0f) */
    float   this_blk_hi;         /* Blend-If top-layer black split end    [this_blk_lo, 1.0] (default 0.0f) */
    float   this_wht_lo;         /* Blend-If top-layer white split start  [0.0, 1.0] (default 1.0f) */
    float   this_wht_hi;         /* Blend-If top-layer white split end    [this_wht_lo, 1.0] (default 1.0f) */
    float   protect_thresh;      /* protect_mask >= protect_thresh -> exact 0-ULP bit-identical base RGB [0.5, 1.0] (default 0.999f) */
    int32_t input_is_linear;     /* {0 = sRGB, 1 = linear} metadata flag (default 0); blending runs in the provided color space */
    int32_t reserved0;           /* must be 0 */
    int32_t reserved1;           /* must be 0 */
} FditLayerCompositeConfig;

/* Fill out_cfg with the documented defaults. NULL-safe (no-op on NULL). */
FDIT_API void fdit_layer_composite_default_config(FditLayerCompositeConfig* out_cfg);

/* Non-destructive masked layer composite over two interleaved HWC FP32 RGB images [H, W, 3].
 * d_mask_hw_opt is an optional [H, W] single-channel FP32 mask (may be NULL -> weight 1); where
 * present it is sanitized to [0,1], optionally inverted and gamma-feathered (m^gamma). d_protect_hw_opt
 * is an optional [H, W] single-channel FP32 protect map (may be NULL): where p >= protect_thresh the
 * destination receives the exact sanitized base RGB bits (0-ULP fast path). Dual-split Blend-If smooth
 * feathering applies Rec.709 luminance gates on BOTH the top layer (this_*) and the underlying layer
 * (under_*); w_blk(Y,lo,hi) = smoothstep ramp when hi > lo else step at lo, w_wht mirrors it at hi.
 * Effective weight w = opacity * m * w_top(Y_top) * w_under(Y_base); w <= 0 or protect hit copies the
 * base bits exactly. Return codes: 0 success; -1 NULL required pointer (base/top/dst/cfg); -2 invalid
 * dims/overflow/invalid or non-finite cfg (including reversed split bounds or reserved != 0)/misaligned
 * (<4B)/partial overlap (exact in-place dst == base IS allowed); -3 CUDA launch error. Zero hidden
 * allocations/synchronization -> CUDA-Graph capture safe. Non-finite inputs are sanitized fail-closed. */
FDIT_API int32_t fdit_layer_composite_rgb_f32(const float* d_base_rgb_hwc, const float* d_top_rgb_hwc,
                                              const float* d_mask_hw_opt, const float* d_protect_hw_opt,
                                              float* d_dst_rgb_hwc, int32_t width, int32_t height,
                                              const FditLayerCompositeConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#ifdef __cplusplus
static_assert(sizeof(FditLayerCompositeConfig) == 64, "FditLayerCompositeConfig must be 64 bytes");
static_assert(alignof(FditLayerCompositeConfig) == 4, "FditLayerCompositeConfig must have 4-byte alignment");
#else
_Static_assert(sizeof(FditLayerCompositeConfig) == 64, "FditLayerCompositeConfig must be 64 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditLayerCompositeConfig) == 4, "FditLayerCompositeConfig must have 4-byte alignment");
#endif
#endif

#endif /* FERRITE_DIT_LAYER_STACK_H */
