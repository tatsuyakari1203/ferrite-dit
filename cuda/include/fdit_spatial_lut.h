/*
 * fdit_spatial_lut.h -- Wave FD-W18c (ferrite-dit)
 *
 * Pure-CUDA zero-workspace spatially-varying mask-blended 3D tetrahedral LUT.
 * Fuses up to 4 per-region 3D LUTs (each N*N*N*3 float32, standard .cube order:
 * R varies fastest, then G, then B) weighted by semantic/luminosity masks in a
 * single pass, with exact tetrahedral interpolation and a strict 0-ULP protect
 * mask for 3P & Ferrite Studio pipelines.
 *
 * Public ABI: pure C11 POD config + two FDIT_API exports. No CUDA types leak
 * into the config struct (only cudaStream_t appears in the launch signature).
 */
#ifndef FDIT_SPATIAL_LUT_H
#define FDIT_SPATIAL_LUT_H

#include <stdint.h>
#include <cuda_runtime.h> /* cudaStream_t */

/* ------------------------------------------------------------------ */
/* Standard FDIT_API export/import macro                              */
/* ------------------------------------------------------------------ */
#ifndef FDIT_API
#  if defined(_WIN32)
#    if defined(FERRITE_DIT_BUILD_DLL)
#      define FDIT_API __declspec(dllexport)
#    else
#      define FDIT_API __declspec(dllimport)
#    endif
#  else
#    define FDIT_API __attribute__((visibility("default")))
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* Config POD: exactly 40 bytes, 4-byte alignment                     */
/*                                                                    */
/*   lut_size          N in [2, 65]. Each LUT is N*N*N*3 float32 with */
/*                     R fastest: idx = ((b*N + g)*N + r) * 3         */
/*   num_luts          K in [1, 4]                                    */
/*   lut_strength[4]   per-LUT strength in [0,1], default {1,0,0,0}   */
/*   global_opacity    [0,1], default 1.0                             */
/*   protect_thresh    [0.5,1], default 0.999; protect_w >= thresh    */
/*                     forces a bitwise 0-ULP source copy             */
/*   normalize_weights {0 = raw additive blend with residual identity,*/
/*                     1 = scale weights when sum_w > 1}              */
/*   input_is_linear   {0 = sRGB LUT domain,                          */
/*                      1 = linear -> sRGB for lookup -> back}        */
/* ------------------------------------------------------------------ */
typedef struct FditSpatialLutConfig {
    int32_t lut_size;          /* N in [2, 65]                        */
    int32_t num_luts;          /* K in [1, 4]                         */
    float   lut_strength[4];   /* per-LUT strength [0,1]              */
    float   global_opacity;    /* [0,1]                               */
    float   protect_thresh;    /* [0.5,1]                             */
    int32_t normalize_weights; /* {0,1}                               */
    int32_t input_is_linear;   /* {0,1}                               */
} FditSpatialLutConfig;

/* Fill *out_cfg with the documented defaults (NULL-safe no-op). */
FDIT_API void fdit_spatial_lut_default_config(FditSpatialLutConfig* out_cfg);

/*
 * Apply K mask-blended 3D tetrahedral LUTs to an HWC float32 RGB image.
 *
 *   d_src_rgb_hwc     : width*height*3 float32 device source (HWC interleaved)
 *   d_dst_rgb_hwc     : width*height*3 float32 device destination (may equal src)
 *   d_luts_packed_f32 : K contiguous N*N*N*3 float32 LUTs (.cube order: R fastest)
 *   d_masks_khw_opt   : optional; NULL => LUT0 weight 1.0, LUTs 1..K-1 weight 0.0.
 *                       Non-NULL => plane k at d_masks_khw_opt + (size_t)k*W*H,
 *                       per-pixel weight clamped to [0,1].
 *   d_protect_hw_opt  : optional W*H float32 protect map in [0,1]. When the mask
 *                       value >= protect_thresh the source pixel is copied with a
 *                       strict 0-ULP bitwise transform. NULL => protect_w = 0.0.
 *   cfg               : validated strictly; see FditSpatialLutConfig ranges.
 *   stream            : CUDA stream (may be 0 / default). Graph-capture safe:
 *                       performs zero allocations and zero memcpys.
 *
 * Returns:  0 success, -1 bad arguments/NULL pointers, -2 invalid shape/range/
 *           misalignment/partial overlap/non-finite config fields,
 *           -3 CUDA error. All validation is
 *           host-side; kernel launch errors are reported via cudaGetLastError.
 */
FDIT_API int32_t fdit_spatial_lut_apply_rgb_f32(
    const float* d_src_rgb_hwc,
    float*       d_dst_rgb_hwc,
    const float* d_luts_packed_f32,
    const float* d_masks_khw_opt,      /* may be NULL */
    const float* d_protect_hw_opt,     /* may be NULL */
    int32_t width, int32_t height,
    const FditSpatialLutConfig* cfg,
    cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

/* Compile-time layout guarantees (standard alignof; never GNU __alignof__). */
static_assert(sizeof(FditSpatialLutConfig) == 40,
              "FditSpatialLutConfig must be exactly 40 bytes");
static_assert(alignof(FditSpatialLutConfig) == 4,
              "FditSpatialLutConfig must have 4-byte alignment");
#endif /* __cplusplus */

#endif /* FDIT_SPATIAL_LUT_H */
