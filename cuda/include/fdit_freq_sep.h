#ifndef FDIT_FREQ_SEP_H
#define FDIT_FREQ_SEP_H

/*
 * Ferrite-DiT Wave FD-W21c — Pure-CUDA 3-Band Frequency Separation &
 * Pore-Preserving Local 3D Clarity Engine (fdit_freq_sep) for professional
 * studio skin/fabric retouching pipelines.
 *
 * Three C ABI exports added to libferrite_dit.so:
 *   - `fdit_freq_sep_default_config`: fills the pointer-free POD config with
 *     the documented defaults (NULL-safe no-op).
 *   - `fdit_freq_sep_workspace_bytes`: exact caller workspace size for a WxH
 *     image = 4 float planes of W*H elements each (`L_src`, `L_tmp`,
 *     `L_fine`, `L_coarse`); returns 0 on invalid dims or size_t overflow.
 *   - `fdit_freq_sep_apply_rgb_f32`: full decomposition/reconstruction pipeline
 *     over device buffers: source RGB [H,W,3] f32, optional skin mask [H,W]
 *     f32, optional protect mask [H,W] f32, destination RGB [H,W,3] f32.
 *     ZERO internal cudaMalloc/cudaFree/cudaDeviceSynchronize — 100% caller
 *     workspace, 100% CUDA-Graph capture safe (kernel launches only on the
 *     caller stream). In-place `dst == src` IS allowed (luma is extracted into
 *     the workspace before any destination write).
 *
 * Pipeline contract (all stages run as static kernels on the caller stream):
 *   a) Sanitize: per-channel finite check (non-finite -> 0), sRGB->linear
 *      decode when input_is_linear==0, clamp [0,1]; Rec.709 luma
 *      L = 0.2126*r + 0.7152*g + 0.0722*b stored in plane L_src.
 *   b) Coalesced H+V replicate-padded separable box blur of L_src with
 *      pore_radius -> L_fine (divisor exactly (2R+1): every replicated border
 *      tap counts as its own term, so flat images have zero border error).
 *   c) Coalesced H+V replicate-padded separable box blur of L_fine with
 *      volume_radius -> L_coarse.
 *   d) Band decomposition: High = L_src - L_fine (natural pores/eyelashes),
 *      Mid = L_fine - L_coarse (facial/fabric contour relief), Low = L_coarse.
 *   e) Reconstruct per pixel (exact bitwise passthrough when the protect mask
 *      >= protect_thresh OR opacity <= 0.0f):
 *        eff_mid_gain = mid_clarity * (1 - sm + sm * skin_mid_scale)
 *        delta_mid    = clamp(Mid * eff_mid_gain, -halo_clamp, halo_clamp)
 *        L_new        = clamp01(Low + Mid + delta_mid
 *                               - low_smooth*sm*(L_fine-L_coarse)*0.5f
 *                               + High*high_gain)
 *      RGB scaled proportionally by L_new / max(L_src, 1e-5) (additive delta
 *      near black, L_src < 1e-3), blended with opacity, clamped [0,1].
 */
#include <stddef.h>
#include <stdint.h>

/* The public API takes a cudaStream_t; include the CUDA runtime when it is
 * reachable (nvcc / CUDA-toolkit consumers). For strict-C11 consumers without
 * the toolkit headers on the include path, fall back to the canonical opaque
 * stream typedef so this header stays self-contained and compiles cleanly
 * under gcc -std=c11 -Wall -Wextra -Werror -pedantic. */
#if defined(__has_include)
#  if __has_include(<cuda_runtime.h>)
#    include <cuda_runtime.h>
#    define FDIT_FREQ_SEP_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_FREQ_SEP_CUDA_RUNTIME_INCLUDED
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

/* Frequency-separation configuration (pure-C11 POD: sizeof == 48, alignof == 4). */
typedef struct FditFreqSepConfig {
    int32_t pore_radius;      /* High/Mid boundary box radius [1,8]; preserves natural pores. Default 3. */
    int32_t volume_radius;    /* Mid/Low boundary box radius (> pore_radius, <= 32); 3D contour relief. Default 16. */
    float   low_smooth;       /* blend uneven Low skin blotches toward extra-smooth Low [0.0,1.0]. Default 0.0f. */
    float   mid_clarity;      /* 3D contour micro-contrast gain on Mid band [-1.0,2.0]. Default 0.35f. */
    float   high_gain;        /* High-frequency pore/eyelash gain [0.0,2.0]; 1.0 = exact untouched pores. Default 1.0f. */
    float   halo_clamp;       /* hard clamp on |Mid| boost to prevent edge haloing [0.02,0.50]. Default 0.12f. */
    float   skin_mid_scale;   /* multiplier on mid_clarity inside skin_mask [0.0,1.5]. Default 0.55f. */
    float   opacity;          /* overall blend opacity [0.0,1.0]. Default 1.0f. */
    float   protect_thresh;   /* protect_mask >= protect_thresh -> exact 0-ULP passthrough [0.5,1.0]. Default 0.999f. */
    int32_t input_is_linear;  /* {0 = sRGB, 1 = linear}. Default 0. */
    int32_t reserved0;        /* must be 0. */
    int32_t reserved1;        /* must be 0. */
} FditFreqSepConfig;

#ifdef __cplusplus
static_assert(sizeof(FditFreqSepConfig) == 48, "FditFreqSepConfig must be exactly 48 bytes");
static_assert(alignof(FditFreqSepConfig) == 4, "FditFreqSepConfig must be 4-byte aligned");
#else
_Static_assert(sizeof(FditFreqSepConfig) == 48, "FditFreqSepConfig must be exactly 48 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditFreqSepConfig) == 4, "FditFreqSepConfig must be 4-byte aligned");
#endif
#endif

/* Fill out_cfg with documented defaults; NULL-safe no-op. */
FDIT_API void fdit_freq_sep_default_config(FditFreqSepConfig* out_cfg);

/* Exact caller workspace requirement: 4 float planes of W*H elements each.
 * Returns 0 when width <= 0 / height <= 0 or the byte count overflows size_t. */
FDIT_API size_t fdit_freq_sep_workspace_bytes(int32_t width, int32_t height);

/* Pure-CUDA 3-band frequency separation & local clarity engine (see pipeline
 * contract above). All image pointers are device pointers; cfg is a host
 * pointer; stream may be NULL (default). Returns: 0 success; -1 NULL required
 * pointer (src/dst/cfg); -2 invalid dims/overflow/non-finite or out-of-range
 * cfg/volume_radius<=pore_radius/reserved!=0/misaligned (<4B)/undersized or
 * NULL workspace/output-vs-workspace or output-vs-inputs overlap (dst==skin or
 * dst==protect rejected; in-place dst==src IS allowed); -3 CUDA launch error. */
FDIT_API int32_t fdit_freq_sep_apply_rgb_f32(const float* d_src_rgb_hwc,
                                             const float* d_skin_mask_opt,
                                             const float* d_protect_mask_opt,
                                             float* d_dst_rgb_hwc,
                                             float* d_workspace_f32,
                                             size_t workspace_bytes,
                                             int32_t width,
                                             int32_t height,
                                             const FditFreqSepConfig* cfg,
                                             cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_FREQ_SEP_H */
