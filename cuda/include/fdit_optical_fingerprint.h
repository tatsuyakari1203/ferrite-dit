/* fdit_optical_fingerprint.h -- Wave FD-W16b (FM-38, AnyBokeh arXiv:2606.31959)
 *
 * Pure-CUDA Signed CoC + Disparity Optical Fingerprint Estimator.
 * Pure-C11 POD config/result structs + two C ABI exports. No C++ names leak
 * into the public surface beyond the optional static_asserts below.
 */
#ifndef FDIT_OPTICAL_FINGERPRINT_H
#define FDIT_OPTICAL_FINGERPRINT_H

#include <stdint.h>
#include <cuda_runtime.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef FERRITE_DIT_BUILD_DLL
    #define FDIT_API __declspec(dllexport)
  #else
    #define FDIT_API __declspec(dllimport)
  #endif
#else
  #define FDIT_API __attribute__((visibility("default")))
#endif

#if defined(__cplusplus) && !defined(FDIT_STATIC_ASSERT_DEFINED)
  #if __cplusplus >= 201103L
    #define FDIT_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
    #define FDIT_STATIC_ASSERT_DEFINED
  #endif
#elif !defined(__cplusplus) && !defined(FDIT_STATIC_ASSERT_DEFINED)
  #if __STDC_VERSION__ >= 201112L
    #define FDIT_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
    #define FDIT_STATIC_ASSERT_DEFINED
  #endif
#endif

#ifdef FDIT_STATIC_ASSERT_DEFINED
  #define FDIT_FP_SA(cond, msg) FDIT_STATIC_ASSERT(cond, msg)
#else
  #define FDIT_FP_SA(cond, msg)
#endif

/* Standard alignment operators: C++11 alignof / C11 _Alignof (MSVC-safe;
 * MSVC C mode lacks _Alignof before C23, so the asserts are skipped there). */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define FDIT_ALIGNOF(T) alignof(T)
  #define FDIT_HAS_ALIGNOF 1
#elif !defined(__cplusplus) && defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) && !defined(_MSC_VER)
  #define FDIT_ALIGNOF(T) _Alignof(T)
  #define FDIT_HAS_ALIGNOF 1
#endif

typedef struct FditOpticalFingerprintConfig {
    /* --- 8 floats (32 bytes) --- */
    float sigma_small;         /* small-scale Gaussian sigma (px), default 1.25f   */
    float sigma_large;         /* large-scale Gaussian sigma (px), default 3.0f    */
    float grad_thresh;         /* gradient magnitude gate, default 0.02f           */
    float min_depth_m;         /* near depth clamp (m), default 0.05f              */
    float max_depth_m;         /* far depth clamp (m), default 200.0f              */
    float max_coc_px;          /* circle-of-confusion clamp (px), default 24.0f    */
    float sigma_to_coc_scale;  /* sigma_b -> CoC scale, default 1.0f               */
    float huber_delta;         /* robust loss delta, default 0.75f                 */
    /* --- 2 int32 (8 bytes) --- */
    int32_t min_inliers;       /* minimum valid winners to fit, default 16         */
    int32_t input_is_linear;   /* 0 = sRGB gamma encoded, 1 = already linear       */
} FditOpticalFingerprintConfig; /* sizeof == 40, alignof == 4 */

FDIT_FP_SA(sizeof(FditOpticalFingerprintConfig) == 40, "config must be 40 bytes");
#ifdef FDIT_HAS_ALIGNOF
FDIT_FP_SA(FDIT_ALIGNOF(FditOpticalFingerprintConfig) == 4, "config alignment must be 4");
#endif

typedef struct FditOpticalFingerprintResult {
    /* --- 8 floats + int32 + float (40 bytes) --- */
    float focus_disparity;        /* recovered d_f (1/m)                          */
    float focus_depth_m;          /* recovered focal plane depth (m)              */
    float blur_slope_k;           /* blur-vs-disparity slope k (px per unit d)    */
    float field_curvature_c;      /* field curvature coefficient c                */
    float cat_eye_vignette;       /* cat-eye vignetting metric in [0,1]           */
    float aperture_aspect;        /* aperture aspect ratio in [0.25,4]            */
    float chromatic_aberration_px;/* lateral CA centroid shift (px)               */
    float residual_rmse_px;       /* final IRLS residual RMSE (px)                */
    int32_t inlier_count;         /* number of robust inliers                     */
    float confidence;             /* fit confidence in [0,1]                      */
} FditOpticalFingerprintResult; /* sizeof == 40, alignof == 4 */

FDIT_FP_SA(sizeof(FditOpticalFingerprintResult) == 40, "result must be 40 bytes");
#ifdef FDIT_HAS_ALIGNOF
FDIT_FP_SA(FDIT_ALIGNOF(FditOpticalFingerprintResult) == 4, "result alignment must be 4");
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Fill *out_cfg with Wave FD-W16b defaults. NULL-safe no-op. */
FDIT_API void fdit_optical_fingerprint_default_config(FditOpticalFingerprintConfig* out_cfg);

/* Estimate the signed CoC / disparity optical fingerprint.
 *
 * d_rgb_hwc      : device pointer, HWC float RGB (linear or sRGB per cfg).
 * d_depth_hw     : device pointer, HW float metric depth (meters).
 * cfg            : host pointer to config (may be NULL -> use defaults internally? No: NULL cfg is rejected with -1).
 * out_result     : host pointer for the result struct (NULL => skip D2H so the call is CUDA-Graph capturable).
 * d_signed_coc_hw_opt : device pointer for the signed CoC map output (NULL => skip map write).
 * stream         : CUDA stream (0 = default).
 *
 * Returns 0 on success, -1 on null/both-output-null misuse, -2 on invalid
 * parameters/pointers/overlap, -3 on a CUDA runtime error. Zero cudaMalloc is
 * performed inside this API (static __device__ scratch only).
 */
FDIT_API int32_t fdit_optical_fingerprint_estimate_f32(
    const float* d_rgb_hwc,
    const float* d_depth_hw,
    int32_t width,
    int32_t height,
    const FditOpticalFingerprintConfig* cfg,
    FditOpticalFingerprintResult* out_result,
    float* d_signed_coc_hw_opt,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_OPTICAL_FINGERPRINT_H */
