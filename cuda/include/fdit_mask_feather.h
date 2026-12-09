#ifndef FDIT_MASK_FEATHER_H
#define FDIT_MASK_FEATHER_H

/*
 * Ferrite-DiT Wave FD-W18d — Pure-CUDA Edge-Aware Guided Mask Refinement,
 * Choke/Expand & Soft Feather (fdit_mask_feather) for professional studio
 * multi-mask grading (hair/silk/skin/subject-vs-BG anti-halo edge refinement).
 *
 * Three C ABI exports added to libferrite_dit.so:
 *   - `fdit_mask_feather_default_config`: fills the pointer-free POD config
 *     with the documented defaults (NULL-safe no-op).
 *   - `fdit_mask_feather_workspace_bytes`: exact caller workspace size for a
 *     WxH image = 8 float planes of W*H elements each (returns 0 on invalid
 *     dims / size_t overflow).
 *   - `fdit_mask_feather_f32`: full refinement pipeline over device buffers:
 *       guide RGB [H,W,3] f32, raw mask [H,W] f32, optional protect [H,W] f32,
 *       refined mask out [H,W] f32. ZERO internal cudaMalloc/cudaFree/
 *       cudaDeviceSynchronize — 100% caller workspace, 100% CUDA-Graph capture
 *       safe (kernel launches only on the caller stream).
 *
 * Pipeline contract (all stages run as static kernels on the caller stream):
 *   a) Sanitize: per-channel finite check (non-finite -> 0), sRGB->linear
 *      decode when input_is_linear==0, clamp [0,1]; Rec.709 luma
 *      I = 0.2126*r + 0.7152*g + 0.0722*b. Raw mask p = isfinite(m) ?
 *      clamp01(m) : 0.0f.
 *   b) Optional separable morphological choke/expand (choke_px != 0, radius
 *      |choke_px| clamped to image bounds): <0 erodes (min filter), >0 dilates
 *      (max filter); horizontal pass then vertical pass into p. Boundary taps
 *      clamp their source index to [0,W-1]/[0,H-1] (replicate padding).
 *   c) Optional He Guided Filter (guided_radius > 0): exact O(1)-per-pixel
 *      separable sliding-window box means (replicate-padded window semantics:
 *      mean_j = (1/(2R+1)) * sum_{i=j-R}^{j+R} x[clamp(i,0,dim-1)] — the divisor
 *      is exactly (2R+1), each replicated boundary tap counted as its own term)
 *      of I, p, I*I, I*p -> mean_I,
 *      mean_p, mean_II, mean_Ip; then per-pixel var_I = fmaxf(0, mean_II -
 *      mean_I*mean_I), cov_Ip = mean_Ip - mean_I*mean_p, a = cov_Ip/(var_I+eps),
 *      b = mean_p - a*mean_I; then separable box means of a and b -> mean_a,
 *      mean_b; q = mean_a*I + mean_b.
 *   d) Post-refine feather & fail-closed locks: q = clamp01(q); when
 *      feather_gamma != 1.0f and 0 < q < 1 apply powf(q, feather_gamma); snap
 *      q < noise_floor -> exact 0.0f; q > 1.0f - ceil_snap -> exact 1.0f; if a
 *      protect map is supplied and isfinite(prot) && prot >= protect_thresh,
 *      force exact 0.0f (fail-closed 0-ULP lock).
 */
#include <stddef.h>
#include <stdint.h>

/* The public API takes a cudaStream_t; include the CUDA runtime when it is
 * reachable (nvcc / CUDA-toolkit consumers). For strict-C11 consumers without
 * the toolkit headers on the include path, fall back to the canonical opaque
 * stream typedef so this header stays self-contained and compiles cleanly
 * under gcc -std=c11 -Wall -Wextra -Werror. */
#if defined(__has_include)
#  if __has_include(<cuda_runtime.h>)
#    include <cuda_runtime.h>
#    define FDIT_MASK_FEATHER_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_MASK_FEATHER_CUDA_RUNTIME_INCLUDED
typedef struct CUstream_st* cudaStream_t;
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

/* Mask-feather configuration (pure-C11 POD: sizeof == 32, alignof == 4). */
typedef struct FditMaskFeatherConfig {
    int32_t choke_px;        /* signed morphological choke/expand [-12,+12]; <0 erodes (min), >0 dilates (max), 0 skips. Default 0. */
    int32_t guided_radius;   /* He Guided Filter separable box radius [0,32]; 0 disables. Default 12. */
    float   guided_eps;      /* He Guided Filter regularization [1e-6f, 1.0f]. Default 1e-3f. */
    float   feather_gamma;   /* mid-slope feather gamma [0.25f, 4.0f]; 1.0 = identity. Default 1.0f. */
    float   noise_floor;     /* values < noise_floor snap to exact 0.0f [0.0f, 0.25f]. Default 0.002f. */
    float   ceil_snap;       /* values > 1.0f - ceil_snap snap to exact 1.0f [0.0f, 0.25f]. Default 0.002f. */
    float   protect_thresh;  /* protect_mask >= protect_thresh forces exact 0.0f [0.5f, 1.0f]. Default 0.999f. */
    int32_t input_is_linear; /* {0 = sRGB guide, 1 = linear guide}. Default 0. */
} FditMaskFeatherConfig;

#ifdef __cplusplus
static_assert(sizeof(FditMaskFeatherConfig) == 32, "FditMaskFeatherConfig must be exactly 32 bytes");
static_assert(alignof(FditMaskFeatherConfig) == 4, "FditMaskFeatherConfig must be 4-byte aligned");
#else
_Static_assert(sizeof(FditMaskFeatherConfig) == 32, "FditMaskFeatherConfig must be exactly 32 bytes");
_Static_assert(_Alignof(FditMaskFeatherConfig) == 4, "FditMaskFeatherConfig must be 4-byte aligned");
#endif

/* Fill out_cfg with documented defaults; NULL-safe no-op. */
FDIT_API void fdit_mask_feather_default_config(FditMaskFeatherConfig* out_cfg);

/* Exact caller workspace requirement: 8 float planes of W*H elements each.
 * Returns 0 when width <= 0 / height <= 0 or the byte count overflows size_t. */
FDIT_API size_t fdit_mask_feather_workspace_bytes(int32_t width, int32_t height);

/* Edge-aware guided mask refinement (see pipeline contract above). All pointers
 * are device pointers; cfg is a host pointer; stream may be NULL (default).
 * Returns: 0 success; -1 NULL required pointer (guide/raw/out/cfg);
 *          -2 invalid dims/overflow/non-finite cfg/out-of-range cfg/misaligned (<4B)/
 *             overlapping output-vs-workspace or output-vs-inputs or workspace-vs-inputs/
 *             undersized or NULL workspace; -3 CUDA launch error (cudaGetLastError). */
FDIT_API int32_t fdit_mask_feather_f32(const float* d_guide_rgb_hwc,
                                       const float* d_raw_mask_hw,
                                       const float* d_protect_hw_opt,
                                       float* d_out_mask_hw,
                                       float* d_workspace_f32,
                                       size_t workspace_bytes,
                                       int32_t width,
                                       int32_t height,
                                       const FditMaskFeatherConfig* cfg,
                                       cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_MASK_FEATHER_H */
