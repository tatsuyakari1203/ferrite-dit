/*
 * fdit_tone_curve.h -- Wave FD-W21b (ferrite-dit)
 *
 * Pure-CUDA monotonic Fritsch-Carlson cubic Hermite parametric tone curve with
 * per-channel RGB / luminance-preserving masked curve engine and SMEM LUT
 * evaluation. Fritsch-Carlson tangents are precomputed on the HOST in FP64 and
 * passed to the kernel by value (constant memory): zero device allocations,
 * zero spline solve on GPU, 100% CUDA-Graph capture/replay safe.
 *
 * Public ABI: pure C11 POD config + two FDIT_API exports. No CUDA types leak
 * into the config struct (only cudaStream_t appears in the launch signature).
 */
#ifndef FDIT_TONE_CURVE_H
#define FDIT_TONE_CURVE_H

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

#define FDIT_TONE_CURVE_MAX_KNOTS 16

/* ------------------------------------------------------------------ */
/* Per-channel curve POD: exactly 136 bytes, 4-byte alignment         */
/*                                                                    */
/*   num_knots  N in [2, 16] (default 2: (0,0)->(1,1) identity)       */
/*   x[N]       strictly increasing in [0,1], x[0]==0, x[N-1]==1      */
/*   y[N]       knot outputs in [0,1]                                 */
/*   enabled    {0 = skip/identity, 1 = active}                       */
/* ------------------------------------------------------------------ */
typedef struct FditCurveChannel {
    int32_t num_knots;                         /* [2, 16]             */
    float   x[FDIT_TONE_CURVE_MAX_KNOTS];      /* strictly increasing */
    float   y[FDIT_TONE_CURVE_MAX_KNOTS];      /* outputs in [0,1]    */
    int32_t enabled;                           /* {0, 1}              */
} FditCurveChannel;

/* ------------------------------------------------------------------ */
/* Config POD: 4 channels + 6 scalars = 4*136 + 24 = 568 bytes,       */
/* 4-byte alignment                                                   */
/*                                                                    */
/*   master          applied to all 3 channels (or luminance-preserving*/
/*                   mode when preserve_chroma == 1)                  */
/*   red/green/blue  per-channel RGB curves                            */
/*   opacity         [0,1], default 1.0                               */
/*   protect_thresh  [0.5,1], default 0.999; protect >= thresh forces */
/*                   an exact 0-ULP source copy                       */
/*   preserve_chroma {0 = per-channel RGB curve,                      */
/*                    1 = master curve scales RGB ratio by f(Y)/Y     */
/*                      preserving hue/chroma}, default 0             */
/*   invert_mask     {0,1}, default 0                                  */
/*   input_is_linear {0 = sRGB domain, 1 = linear}, default 0         */
/*   reserved        must be 0                                        */
/* ------------------------------------------------------------------ */
typedef struct FditToneCurveConfig {
    FditCurveChannel master;   /* all channels / luma-preserving mode */
    FditCurveChannel red;      /* R channel curve                     */
    FditCurveChannel green;    /* G channel curve                     */
    FditCurveChannel blue;     /* B channel curve                     */
    float   opacity;           /* [0,1], default 1.0f                 */
    float   protect_thresh;    /* [0.5,1], default 0.999f             */
    int32_t preserve_chroma;   /* {0,1}, default 0                    */
    int32_t invert_mask;       /* {0,1}, default 0                    */
    int32_t input_is_linear;   /* {0,1}, default 0                    */
    int32_t reserved;          /* must be 0                           */
} FditToneCurveConfig;

/* Fill *out_cfg with the documented defaults (NULL-safe no-op). */
FDIT_API void fdit_tone_curve_default_config(FditToneCurveConfig* out_cfg);

/*
 * Apply monotonic tone curves to an HWC float32 RGB image with optional mask &
 * protect maps. All pointers are DEVICE pointers. Zero allocations / zero
 * memcpys / zero syncs inside => fully CUDA-Graph capture/replay safe.
 *
 *   d_src_rgb_hwc     : width*height*3 float32 device source (HWC interleaved)
 *   d_mask_hw_opt     : optional W*H float32 mask in [0,1]; NULL => mask=1. NaN/Inf => treated as 0.
 *   d_protect_hw_opt  : optional W*H float32 protect map in [0,1]; value >= protect_thresh forces an
 *                       exact 0-ULP bitwise source copy. NULL => protect = 0. NaN/Inf => treated as 0.
 *   d_dst_rgb_hwc     : device destination; MAY equal src (in-place allowed). dst==mask or dst==protect is rejected.
 *   cfg               : validated strictly host-side (see field ranges above).
 *   stream            : CUDA stream (may be 0 / default). Graph-capture safe.
 *
 * Returns:  0 success; -1 NULL required pointer; -2 invalid dims/overflow/misaligned(<4B)/partial overlap/
 *           invalid or non-finite cfg (num_knots outside [2,16], x not strictly increasing or endpoints not
 *           exactly {0,1}, y outside [0,1], reserved != 0, non-finite/out-of-range scalars); -3 CUDA error.
 */
FDIT_API int32_t fdit_tone_curve_apply_rgb_f32(
    const float* d_src_rgb_hwc,
    const float* d_mask_hw_opt,      /* may be NULL */
    const float* d_protect_hw_opt,   /* may be NULL */
    float*       d_dst_rgb_hwc,      /* may equal src (in-place) */
    int32_t width, int32_t height,
    const FditToneCurveConfig* cfg,
    cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

/* Compile-time layout guarantees (standard alignof; never GNU __alignof__). */
static_assert(sizeof(FditCurveChannel) == 136,
              "FditCurveChannel must be exactly 136 bytes");
static_assert(alignof(FditCurveChannel) == 4,
              "FditCurveChannel must have 4-byte alignment");
static_assert(sizeof(FditToneCurveConfig) == 568,
              "FditToneCurveConfig must be exactly 568 bytes");
static_assert(alignof(FditToneCurveConfig) == 4,
              "FditToneCurveConfig must have 4-byte alignment");
#else  /* __cplusplus */
#if !defined(_MSC_VER)
_Static_assert(sizeof(FditCurveChannel) == 136,
               "FditCurveChannel must be exactly 136 bytes");
_Static_assert(_Alignof(FditCurveChannel) == 4,
               "FditCurveChannel must have 4-byte alignment");
_Static_assert(sizeof(FditToneCurveConfig) == 568,
               "FditToneCurveConfig must be exactly 568 bytes");
_Static_assert(_Alignof(FditToneCurveConfig) == 4,
               "FditToneCurveConfig must have 4-byte alignment");
#endif /* !_MSC_VER */
#endif /* __cplusplus */

#endif /* FDIT_TONE_CURVE_H */
