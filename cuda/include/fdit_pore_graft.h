#ifndef FERRITE_DIT_PORE_GRAFT_H
#define FERRITE_DIT_PORE_GRAFT_H

/*
 * Ferrite-DiT Wave FD-W15a — Pore Grafting + COFb OKLCH Mix (pure CUDA accelerators).
 *
 *   1) `fdit_pore_graft_rgb_f32`: Exact Band-1 bandpass change-gated pore grafting
 *      (3P `imaging_io.py:1432`). Separable 1D horizontal + vertical Gaussian kernels with
 *      exact BORDER_REFLECT_101 boundary folding and truncated radius
 *      R = min(max(1, ceil(3*sigma)), 64). Low-frequency split at sigma_pore, optional
 *      CIE Lab (IEC 61966-2-1 sRGB EOTF -> D65 XYZ -> Lab L in [0,100]) Band-1 bandpass
 *      difference gate (b1 = G(lab, s_b1_lo) - G(lab, s_b1_hi), scaled by 0.01), meso-scale
 *      delta smoothing with boost, smoothstep change gate, high-frequency recombination and
 *      optional protection-map lock to the original image. All temporaries are carved from
 *      the caller-provided 256B-aligned workspace (zero hidden cudaMalloc, 0 B VRAM leak,
 *      CUDA-Graph capture safe). Non-finite input pixels are sanitized to 0.0f so outputs
 *      are always finite; exact in-place d_out == d_ai is allowed.
 *   2) `fdit_cofb_oklch_mix_rgb_f32`: COFb (arXiv:2606.15352) continuous chroma-gated
 *      OKLCH <-> Oklab interpolation. Single-pass kernel, 0 B workspace, CUDA-Graph capture
 *      safe. Per-pixel blend of the linear-Oklab lerp and the shortest-arc polar OKLCH lerp
 *      gated by the continuous differentiable chroma weight w = C_eff^n / (C_eff^n + sigma^n)
 *      with C_eff = min(C_a, C_b) evaluated stably via r = C_eff / sigma; w = 1/(1+r^-n).
 *      Exact endpoint invariants: t <= 0 -> bitwise copy of A, t >= 1 -> bitwise copy of B.
 *
 * All device pointers must be 4-byte aligned cudaMalloc'd allocations (the pore-graft workspace
 * must be 256-byte aligned); in-place operation is allowed exactly where documented below.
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

/* Pore-graft / COFb configuration (pure-C11 POD: sizeof == 32, alignof == 4). */
typedef struct FditPoreGraftConfig {
    float   sigma_pore;        /* low-frequency pore sigma in [0.6, 8.0], default 1.8f */
    float   pore_strength;     /* high-frequency graft strength in [0.0, 1.0], default 0.85f */
    float   defect_thresh;     /* Band-1 change gate threshold in [1e-4, 1.0], default 0.045f */
    float   meso_boost;        /* meso-scale delta boost in [0.0, 4.0], default 1.35f */
    int32_t bandpass_gate;     /* 1 = CIE Lab Band-1 gate, 0 = RGB abs-diff gate; default 1 */
    int32_t input_is_linear;   /* 0 = sRGB [0,1], 1 = linear RGB [0,1]; default 0 */
    float   b1_lo_mult;        /* s_b1_lo = clamp(sigma_pore*b1_lo_mult, 0.8, 1.5), [0.1, 2.0], default 0.56f */
    float   b1_hi_mult;        /* s_b1_hi = clamp(sigma_pore*b1_hi_mult, 8.0, 20.0), [2.0, 16.0], default 7.8f */
} FditPoreGraftConfig;

/* Fill out_cfg with the documented defaults. NULL-safe (no-op on NULL). */
FDIT_API void fdit_pore_graft_default_config(FditPoreGraftConfig* out_cfg);

/* Required caller-allocated 256B-aligned workspace bytes for fdit_pore_graft_rgb_f32 at the given
 * dimensions and bandpass gate flag (all intermediate buffers inside are 256B aligned relative to
 * the base). Invalid dims (width/height <= 0) or bandpass_gate not in {0, 1} -> -2. The returned
 * layout is identical for both gate values so a single allocation serves every call site. */
FDIT_API int64_t fdit_pore_graft_workspace_bytes(int32_t width, int32_t height, int32_t bandpass_gate);

/* Exact Band-1 bandpass change-gated pore grafting over two interleaved HWC FP32 RGB images
 * [H, W, 3]. d_protect_hw_opt is an optional [H, W] single-channel FP32 map (may be NULL): where
 * p = clamp(protect[i], 0, 1), the output locks toward the original image, out = out*(1-p)+orig*p.
 * Non-finite input pixels are sanitized to 0.0f so outputs are always finite. Exact in-place full
 * aliasing among the equally sized RGB buffers (d_out == d_orig / d_out == d_ai) allowed; cross-size
 * aliases (e.g., d_out == d_protect), any overlap with the caller workspace, and partial overlap -> -2;
 * NULL required pointers -> -1; misalignment / bad dims / invalid cfg / insufficient workspace -> -2.
 * Zero hidden cudaMalloc (all temporaries carved from d_workspace), CUDA-Graph capture safe. */
FDIT_API int32_t fdit_pore_graft_rgb_f32(const float* d_orig_rgb_hwc, const float* d_ai_rgb_hwc,
                                         const float* d_protect_hw_opt, float* d_out_rgb_hwc,
                                         void* d_workspace, int64_t workspace_bytes,
                                         int32_t width, int32_t height,
                                         const FditPoreGraftConfig* cfg, cudaStream_t stream);

/* COFb continuous chroma-gated OKLCH <-> Oklab interpolation over two interleaved HWC FP32 RGB
 * images [H, W, 3]. Per-pixel blend factor t = clamp(d_t_hw_opt ? d_t_hw_opt[i] : t_scalar, 0, 1)
 * where d_t_hw_opt is an optional [H, W] single-channel FP32 map (may be NULL). Chroma gate
 * w = C_eff^n / (C_eff^n + sigma^n) with C_eff = min(C_a, C_b) blends polar OKLCH and linear Oklab
 * interpolation per pixel; achromatic endpoints fall back smoothly to linear Oklab (zero chroma bow).
 * Exact endpoint invariants: t <= 0 -> bitwise copy of A, t >= 1 -> bitwise copy of B (finite inputs).
 * Exact in-place d_out == d_rgb_a / d_out == d_rgb_b full aliasing allowed; partial overlap -> -2;
 * NULL required pointers -> -1; chroma_n outside [1, 12], chroma_sigma outside [1e-4, 0.5],
 * non-finite params, misalignment -> -2. 0 B workspace, CUDA-Graph capture safe. */
FDIT_API int32_t fdit_cofb_oklch_mix_rgb_f32(const float* d_rgb_a_hwc, const float* d_rgb_b_hwc,
                                             const float* d_t_hw_opt, float* d_out_rgb_hwc,
                                             int32_t width, int32_t height,
                                             float t_scalar, float chroma_n, float chroma_sigma,
                                             int32_t input_is_linear, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#ifdef __cplusplus
static_assert(sizeof(FditPoreGraftConfig) == 32, "FditPoreGraftConfig must be 32 bytes");
static_assert(alignof(FditPoreGraftConfig) == 4, "FditPoreGraftConfig must have 4-byte alignment");
#endif

#endif /* FERRITE_DIT_PORE_GRAFT_H */
