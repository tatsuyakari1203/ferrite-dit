/* fdit_guided_diff_mask.h — Wave FD-W17f: Pure-CUDA Guided Difference-Driven
 * Seamless Mask Generator (fdit_guided_diff_mask).
 *
 * Mirrors 3P ADR-16 build_guided_diff_mask:
 *   Ottosson OKLab deltaE smoothstep -> optional envelope -> separable He
 *   Guided Filter on OKLab L -> fail-closed 0-ULP protect_mask & noise-floor.
 *
 * Pure-C11 POD config + C ABI exports. ZERO internal cudaMalloc: the caller
 * supplies the exact workspace returned by fdit_guided_diff_mask_workspace_bytes()
 * so every entry point is 100% CUDA-Graph safe and leaks 0 B.
 */
#ifndef FDIT_GUIDED_DIFF_MASK_H
#define FDIT_GUIDED_DIFF_MASK_H

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#ifndef FDIT_API
#if defined(_WIN32)
#if defined(FERRITE_DIT_BUILD_DLL)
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

/* Guided difference-mask tuning parameters (8 scalars, sizeof==32, alignof==4). */
typedef struct FditGuidedDiffMaskConfig {
    float de_low;          /* OKLab deltaE lower smoothstep edge [0.0, 0.5]      (default 0.015f) */
    float de_high;         /* OKLab deltaE upper smoothstep edge (>de_low, <=1.0)(default 0.065f) */
    float guided_eps;      /* He Guided Filter regularization [1e-6, 1.0]        (default 1e-3f)  */
    float noise_floor;     /* values < noise_floor clamped to exact 0.0f [0.0, 0.25] (default 0.004f) */
    float protect_thresh;  /* protect_mask >= protect_thresh forces exact 0.0f [0.5, 1.0] (default 0.999f) */
    int32_t guided_radius; /* He Guided Filter box radius [1, 32]                (default 16)    */
    int32_t dilate_radius; /* edge-stopped dilation radius [0, 12]               (default 4)     */
    int32_t input_is_linear; /* {0 = sRGB, 1 = linear}                           (default 0)     */
} FditGuidedDiffMaskConfig;

/* Fill *out_cfg with the documented default configuration. NULL-safe no-op. */
FDIT_API void fdit_guided_diff_mask_default_config(FditGuidedDiffMaskConfig* out_cfg);

/* Exact caller workspace size (bytes) for width x height: 7 float planes of W*H
 * (I, p, mean_I, mean_p, mean_II, mean_Ip, tmp). Returns 0 on invalid dims or
 * overflow. The API performs no internal allocation against this buffer. */
FDIT_API size_t fdit_guided_diff_mask_workspace_bytes(int32_t width, int32_t height);

/* Compute the seamless difference-driven mask into d_out_mask_hw (W*H floats).
 *
 *   d_base_rgb_hwc / d_edit_rgb_hwc : W*H*3 float device arrays (HWC order)
 *   d_envelope_hw_opt               : optional W*H float device array (NULL ok)
 *   d_protect_hw_opt                : optional W*H float device array (NULL ok)
 *   d_out_mask_hw                   : W*H float device array (written)
 *   d_workspace_f32                 : caller workspace of at least
 *                                     fdit_guided_diff_mask_workspace_bytes() bytes
 *   cfg                             : tuning parameters (see default_config)
 *   stream                          : CUDA stream; all work is enqueued here and
 *                                     nothing is synchronized internally, so the
 *                                     call is CUDA-Graph capture safe.
 *
 * Returns:  0 success; -1 a required pointer (base/edit/out/cfg) is NULL;
 *          -2 invalid dimensions, non-finite/out-of-range cfg, misaligned (<4B)
 *            pointers, overlapping output/workspace arguments, or a missing/undersized
 *            workspace; -3 a CUDA error was reported after enqueueing. */
FDIT_API int32_t fdit_guided_diff_mask_f32(const float* d_base_rgb_hwc,
                                           const float* d_edit_rgb_hwc,
                                           const float* d_envelope_hw_opt,
                                           const float* d_protect_hw_opt,
                                           float* d_out_mask_hw,
                                           float* d_workspace_f32,
                                           size_t workspace_bytes,
                                           int32_t width,
                                           int32_t height,
                                           const FditGuidedDiffMaskConfig* cfg,
                                           cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(FditGuidedDiffMaskConfig) == 32, "FditGuidedDiffMaskConfig must be 32 bytes");
static_assert(alignof(FditGuidedDiffMaskConfig) == 4, "FditGuidedDiffMaskConfig must be 4-byte aligned");
#else
_Static_assert(sizeof(FditGuidedDiffMaskConfig) == 32, "FditGuidedDiffMaskConfig must be 32 bytes");
#if !defined(_MSC_VER) /* _Alignof is C11; MSVC pre-C17 mode lacks it */
_Static_assert(_Alignof(FditGuidedDiffMaskConfig) == 4, "FditGuidedDiffMaskConfig must be 4-byte aligned");
#endif
#endif

#endif /* FDIT_GUIDED_DIFF_MASK_H */
