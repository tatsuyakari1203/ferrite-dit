// fdit_white_balance.h -- Wave FD-W23d: Pure-CUDA Bradford CAT16 Chromatic
// Adaptation White Balance (Kelvin + Duv Tint + Neutral Eyedropper protection).
//
// The full 3x3 Bradford chromatic adaptation matrix is precomputed on the HOST
// in double precision (Kang-style daylight/Planckian chromaticity from Kelvin +
// perpendicular CIE-1976-uv Duv shift) and handed to the pixel kernel as nine
// scalar float kernel arguments => zero heavy trig on the GPU, zero internal
// allocations/syncs => 100% CUDA-Graph capture/replay safe. C11-compatible POD
// config + C ABI exports; the apply entry point takes a cudaStream_t so it is
// CUDA-Graph safe by construction.

#ifndef FDIT_WHITE_BALANCE_H_INCLUDED
#define FDIT_WHITE_BALANCE_H_INCLUDED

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
/* FditWhiteBalanceConfig -- 40 bytes, alignof == 4, pointer-free POD. */
/* All ranges validated by the entry points.                          */
/* ------------------------------------------------------------------ */
typedef struct FditWhiteBalanceConfig {
    /* Source white-point colour temperature [2000..25000] K (default 6504). */
    float src_kelvin;
    /* Destination white-point colour temperature [2000..25000] K (default 6504). */
    float dst_kelvin;
    /* Perpendicular Duv tint shift of the SOURCE white point [-0.05..+0.05]   */
    /* in CIE 1976 u'v' space along the Planckian-locus normal (the destination*/
    /* stays on its locus so the tint is not cancelled), positive toward       */
    /* increasing v' (default 0).                                              */
    float tint_duv;
    /* Rec.709 luminance preservation weight [0..1] (default 1): rescales the */
    /* adapted result so its luma tracks the source luma (gain capped at 16x).*/
    float preserve_luma;
    /* Smooth highlight desaturation amount [0..1] (default 0.2): pulls        */
    /* near-white highlights (luma >= 0.7 with smoothstep roll-off) toward     */
    /* neutral grey so white dresses / feathers roll off gently instead of     */
    /* clipping harshly per channel.                                           */
    float highlight_desat;
    /* Overall effect opacity [0..1] (default 1). opacity == 0 is an exact     */
    /* 0-ULP bit copy of the source.                                           */
    float opacity;
    /* Input/output colour domain {0 = sRGB (decode/encode), 1 = linear}       */
    /* (default 0). Finite RGB is clamped into [0,1] BEFORE any powf decode.   */
    int32_t is_linear;
    /* Invert the optional mask weight {0, 1} (default 0).                     */
    int32_t invert_mask;
    /* Reserved; must be {0, 0}.                                               */
    int32_t reserved[2];
} FditWhiteBalanceConfig;

/* Layout invariants: compile-time checked in both C and C++ TUs. */
#ifdef __cplusplus
static_assert(sizeof(FditWhiteBalanceConfig) == 40, "FditWhiteBalanceConfig must be 40 bytes");
static_assert(alignof(FditWhiteBalanceConfig) == 4, "FditWhiteBalanceConfig must be 4-byte aligned");
#else
_Static_assert(sizeof(FditWhiteBalanceConfig) == 40, "FditWhiteBalanceConfig must be 40 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditWhiteBalanceConfig) == 4, "FditWhiteBalanceConfig must be 4-byte aligned");
#endif
#endif

/* ------------------------------------------------------------------ */
/* fdit_white_balance_default_config -- fill *out_cfg with defaults.   */
/* NULL-safe no-op when out_cfg == NULL.                              */
/* ------------------------------------------------------------------ */
FDIT_API void fdit_white_balance_default_config(FditWhiteBalanceConfig* out_cfg);

/* ------------------------------------------------------------------ */
/* fdit_white_balance_compute_matrix -- host-side double-precision     */
/* Bradford CAT16 adaptation matrix                                   */
/*                                                                    */
/*   M = M_XYZ_to_sRGB * M_Bradford^-1 * diag(cone_dst/cone_src)      */
/*       * M_Bradford * M_sRGB_to_XYZ                                 */
/*                                                                    */
/* cfg            : validated config (same ranges as apply_f32)        */
/* out_mat3x3     : row-major 3x3 output (required, non-NULL)          */
/*                                                                    */
/* Returns:  0 success                                                */
/*          -1 NULL required pointer                                  */
/*          -2 invalid / non-finite / out-of-range cfg fields          */
/*             (or reserved != {0,0}), or degenerate white point       */
/* ------------------------------------------------------------------ */
FDIT_API int32_t fdit_white_balance_compute_matrix(const FditWhiteBalanceConfig* cfg,
                                                   float out_mat3x3[9]);

/* ------------------------------------------------------------------ */
/* fdit_white_balance_apply_f32 -- apply the Bradford white balance to*/
/* an interleaved HWC RGB float32 image on `stream`.                  */
/*                                                                    */
/* src           : width*height*3 floats (required)                    */
/* dst           : width*height*3 floats (required)                    */
/* mask          : width*height floats or NULL (all-ones effective     */
/*                 weight). Non-finite mask samples are treated as     */
/*                 zero weight => exact bitwise passthrough there.     */
/* protect_mask  : width*height floats or NULL (never protects).       */
/*                 A pixel whose protect sample is finite and >= 1.0f  */
/*                 is copied bitwise from src (neutral-eyedropper /    */
/*                 protected-skin semantics).                          */
/* width,height  : image dimensions (> 0)                              */
/* cfg           : config (validated; see struct docs)                 */
/* stream        : CUDA stream (0 legal); no internal allocations or    */
/*                 syncs => CUDA-Graph capture/replay safe.            */
/*                                                                    */
/* dst == src IS allowed (in-place; single-pixel independent).         */
/* Partial src/dst overlap and dst aliasing mask/protect are rejected. */
/* If opacity == 0 or the white points coincide (src_kelvin ==         */
/* dst_kelvin && tint_duv == 0), the call degenerates to an exact      */
/* 0-ULP bitwise copy guarded by dst != src.                           */
/*                                                                    */
/* Returns:  0 success                                                 */
/*          -1 NULL required pointer (src/dst/cfg)                     */
/*          -2 invalid dims/overflow/non-finite or out-of-range cfg    */
/*             fields (or reserved != {0,0})/misaligned (<4B)/overlap  */
/*          -3 CUDA launch/copy error (cudaGetLastError())             */
/* ------------------------------------------------------------------ */
FDIT_API int32_t fdit_white_balance_apply_f32(const float* src,
                                              float* dst,
                                              const float* mask,
                                              const float* protect_mask,
                                              int width, int height,
                                              const FditWhiteBalanceConfig* cfg,
                                              cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FDIT_WHITE_BALANCE_H_INCLUDED */
