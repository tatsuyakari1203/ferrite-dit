// fdit_color_wheels.h -- Wave FD-W19e: Pure-CUDA DaVinci-Resolve-Grade 3-Way
// Masked Color Wheels + ASC-CDL (Slope/Offset/Power/Sat) + Pivot S-Curve
// Contrast + OKLab Split-Toning with Exact 0-ULP Mask/Protect Invariance.
//
// ZERO internal cudaMalloc/cudaFree/cudaDeviceSynchronize -> 100% CUDA-Graph
// capture/replay safe. C11-compatible POD config + C ABI exports; the CUDA
// entry point takes a cudaStream_t so it is CUDA-Graph safe by construction.

#ifndef FDIT_COLOR_WHEELS_H_INCLUDED
#define FDIT_COLOR_WHEELS_H_INCLUDED

#include <stdint.h>

#if defined(__has_include)
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#endif
#else
#include <cuda_runtime_api.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* FDIT_API visibility macro (standard FDIT convention).              */
/* ------------------------------------------------------------------ */
#ifndef FDIT_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(FERRITE_DIT_BUILD_DLL) && FERRITE_DIT_BUILD_DLL
#      define FDIT_API __declspec(dllexport)
#    else
#      define FDIT_API __declspec(dllimport)
#    endif
#  else
#    define FDIT_API __attribute__((visibility("default")))
#  endif
#endif /* FDIT_API */

/* ------------------------------------------------------------------ */
/* FditColorWheelsConfig -- 24 scalar fields, sizeof == 96 bytes,     */
/* alignof == 4, pointer-free POD. All ranges validated by the entry. */
/* ------------------------------------------------------------------ */
typedef struct FditColorWheelsConfig {
    /* ASC-CDL RGB slope [0.1, 4.0] (default {1,1,1}). */
    float slope[3];
    /* ASC-CDL RGB offset [-0.5, 0.5] (default {0,0,0}). */
    float offset[3];
    /* ASC-CDL RGB power [0.2, 4.0] (default {1,1,1}). */
    float power[3];
    /* Rec.709 / OKLab chroma saturation [0.0, 2.5] (default 1.0). */
    float saturation;
    /* pivot contrast gain [0.25, 2.5] (default 1.0). */
    float contrast;
    /* contrast pivot luminance [0.05, 0.95] (default 0.435f). */
    float pivot;
    /* OKLab shadow split-tone a [-0.15, 0.15] (default 0.0). */
    float shadow_tint_a;
    /* OKLab shadow split-tone b [-0.15, 0.15] (default 0.0). */
    float shadow_tint_b;
    /* OKLab midtone split-tone a [-0.15, 0.15] (default 0.0). */
    float mid_tint_a;
    /* OKLab midtone split-tone b [-0.15, 0.15] (default 0.0). */
    float mid_tint_b;
    /* OKLab highlight split-tone a [-0.15, 0.15] (default 0.0). */
    float high_tint_a;
    /* OKLab highlight split-tone b [-0.15, 0.15] (default 0.0). */
    float high_tint_b;
    /* split-tone shadow/highlight pivot [0.15, 0.85] (default 0.50f). */
    float split_balance;
    /* overall node opacity [0.0, 1.0] (default 1.0f). */
    float opacity;
    /* protect_mask >= protect_thresh -> exact 0-ULP passthrough [0.5,1.0] (default 0.999f). */
    float protect_thresh;
    /* invert effective mask {0, 1} (default 0). */
    int32_t invert_mask;
    /* input color domain {0 = sRGB, 1 = linear} (default 0). */
    int32_t input_is_linear;
    /* reserved; must be 0. */
    int32_t reserved;
} FditColorWheelsConfig;

/* Layout invariants: compile-time checked in both C and C++ TUs. */
#ifdef __cplusplus
static_assert(sizeof(FditColorWheelsConfig) == 96, "FditColorWheelsConfig must be 96 bytes");
static_assert(alignof(FditColorWheelsConfig) == 4, "FditColorWheelsConfig must be 4-byte aligned");
#else
_Static_assert(sizeof(FditColorWheelsConfig) == 96, "FditColorWheelsConfig must be 96 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditColorWheelsConfig) == 4, "FditColorWheelsConfig must be 4-byte aligned");
#endif
#endif

/* ------------------------------------------------------------------ */
/* fdit_color_wheels_default_config -- fill *out_cfg with defaults.   */
/* NULL-safe no-op when out_cfg == NULL.                              */
/* ------------------------------------------------------------------ */
FDIT_API void fdit_color_wheels_default_config(FditColorWheelsConfig* out_cfg);

/* ------------------------------------------------------------------ */
/* fdit_color_wheels_apply_rgb_f32 -- apply the color-wheels grade to */
/* an interleaved HWC RGB float32 image on `stream`.                  */
/*                                                                    */
/* d_src_rgb_hwc        : width*height*3 floats (required)            */
/* d_mask_hw_opt        : width*height floats or NULL (all-ones eff.) */
/* d_protect_hw_opt     : width*height floats or NULL (never protects)*/
/* d_dst_rgb_hwc        : width*height*3 floats (required)            */
/*                                                                    */
/* dst == src IS allowed (in-place). dst == mask / dst == protect are*/
/* rejected. No internal allocations/syncs -> CUDA-Graph safe.        */
/*                                                                    */
/* Returns:  0 success                                                */
/*          -1 NULL required pointer (src/dst/cfg)                    */
/*          -2 invalid dims/overflow/non-finite or out-of-range cfg   */
/*             (or reserved != 0)/misaligned (<4B)/partial overlap    */
/*          -3 CUDA launch error (cudaGetLastError())                 */
/* ------------------------------------------------------------------ */
FDIT_API int32_t fdit_color_wheels_apply_rgb_f32(const float* d_src_rgb_hwc,
                                                 const float* d_mask_hw_opt,
                                                 const float* d_protect_hw_opt,
                                                 float* d_dst_rgb_hwc,
                                                 int32_t width, int32_t height,
                                                 const FditColorWheelsConfig* cfg,
                                                 cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FDIT_COLOR_WHEELS_H_INCLUDED */
