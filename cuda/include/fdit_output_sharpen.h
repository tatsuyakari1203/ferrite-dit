#ifndef FDIT_OUTPUT_SHARPEN_H
#define FDIT_OUTPUT_SHARPEN_H

/*
 * Ferrite-DiT Wave FD-W23c — Pure-CUDA Luminance-Only Dual-Scale Edge-Aware
 * Output Sharpening & Anti-Halo Clamping (fdit_output_sharpen) for professional
 * studio output grading (micro-detail crispness with ZERO color fringing and
 * ZERO edge halos).
 *
 * Two C ABI exports added to libferrite_dit.so:
 *   - `fdit_output_sharpen_default_config`: fills the pointer-free POD config
 *     with the documented defaults (NULL-safe no-op).
 *   - `fdit_output_sharpen_apply_f32`: full sharpening pipeline over device
 *     buffers: source RGB [H,W,3] f32 -> destination RGB [H,W,3] f32 with an
 *     optional blend mask [H,W] f32 and optional protect map [H,W] f32. Both
 *     optional masks may be NULL. Exact dst==src aliasing (in-place) is fully
 *     supported: the Rec.709 luminance plane is extracted into an internal
 *     single-channel temp BEFORE any dst write, so in-place needs ZERO extra
 *     RGB copy. All scratch memory comes from an internal alloc-once grow-only
 *     cache: zero per-call allocation latency and zero cross-call VRAM growth
 *     (released by the driver at process teardown).
 *
 * Pipeline contract (all stages run as static kernels on the caller stream):
 *   a) Sanitize: per-channel finite check (non-finite -> 0), clamp finite RGB
 *      to [0,1] BEFORE powf when is_linear==0, sRGB->linear decode, clamp again;
 *      Rec.709 luma Y = 0.2126*r + 0.7152*g + 0.0722*b into a separate plane.
 *   b) Dual-scale low-pass: separable box blur of Y — coalesced 1D 256-column
 *      row SMEM H-pass + coalesced 32x8 V-pass, replicate-padded taps with the
 *      EXACT 1/(2r+1) divisor (every replicated boundary tap counts as its own
 *      term). Micro scale radius = micro_radius_px always; macro scale radius =
 *      macro_radius_px only when macro_amount > 0.
 *   c) High-pass details d_micro = Y - Y_micro, d_macro = Y - Y_macro; soft
 *      noise-threshold coring smoothly suppresses |d| < noise_threshold via a
 *      smoothstep ramp (smooth skin/bokeh stays noise-free); weighted sum
 *      delta_Y = micro_amount*d_micro + macro_amount*d_macro; asymmetric
 *      anti-halo overshoot clamp [-halo_clamp_neg, +halo_clamp_pos]; then smooth
 *      highlight/shadow rolloff damping (windows [0.75,1.0] / [0.0,0.25] on Y)
 *      protects clipped whites & deep blacks before Y_new = Y + delta_Y.
 *   d) Luminance-only chroma-preserving apply: scale linear RGB proportionally
 *      by Y_new / max(Y, 1e-6f) (additive fallback lin + delta near pure black,
 *      Y < 1e-3f), re-encode sRGB when is_linear==0, blend by
 *      opacity * san_mask(mask, invert_mask) * (1 - san_mask(protect_mask, 0));
 *      non-finite mask samples sanitize to 0.0f before inversion/clamping; final
 *      RGB clamped to [0,1]. Zero color fringing (pure luma scaling), zero edge
 *      halo (asymmetric clamp + rolloffs). Neutral fast path: opacity==0 or
 *      (micro_amount==0 && macro_amount==0) -> 0-ULP bit-exact copy guarded by
 *      if(dst!=src).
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
#    define FDIT_OUTPUT_SHARPEN_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_OUTPUT_SHARPEN_CUDA_RUNTIME_INCLUDED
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

/* Output-sharpen configuration (pure-C11 POD: sizeof == 56, alignof == 4). */
typedef struct FditOutputSharpenConfig {
    float   micro_amount;       /* micro-scale sharpen amount [0.0f, 3.0f]. Default 0.5f. */
    int32_t micro_radius_px;    /* micro low-pass box radius [1,4]. Default 2. */
    float   macro_amount;       /* macro-scale sharpen amount [0.0f, 2.0f]; 0 skips macro pass. Default 0.4f. */
    int32_t macro_radius_px;    /* macro low-pass box radius [2,12]. Default 4. */
    float   noise_threshold;    /* soft coring threshold [0.0f, 0.15f]. Default 0.01f. */
    float   halo_clamp_pos;     /* positive overshoot clamp [0.01f, 0.5f]. Default 0.1f. */
    float   halo_clamp_neg;     /* negative overshoot clamp [0.01f, 0.5f]. Default 0.1f. */
    float   highlight_rolloff;  /* highlight damping gain loss [0.0f, 1.0f]. Default 0.5f. */
    float   shadow_rolloff;     /* shadow damping gain loss [0.0f, 1.0f]. Default 0.5f. */
    float   opacity;            /* effect blend opacity [0.0f, 1.0f]; 0 -> exact passthrough. Default 1.0f. */
    int32_t is_linear;          /* {0 = sRGB in/out, 1 = linear in/out}. Default 0. */
    int32_t invert_mask;        /* {0,1}: invert the optional blend mask before use. Default 0. */
    int32_t reserved[2];        /* must be zeroed by default_config; ignored otherwise. */
} FditOutputSharpenConfig;

#if defined(__cplusplus)
static_assert(sizeof(FditOutputSharpenConfig) == 56, "FditOutputSharpenConfig must be exactly 56 bytes");
static_assert(alignof(FditOutputSharpenConfig) == 4, "FditOutputSharpenConfig must be 4-byte aligned");
#elif !defined(_MSC_VER) && defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(FditOutputSharpenConfig) == 56, "FditOutputSharpenConfig must be exactly 56 bytes");
_Static_assert(_Alignof(FditOutputSharpenConfig) == 4, "FditOutputSharpenConfig must be 4-byte aligned");
#else
/* Legacy MSVC C / pre-C11 compilers: layout is fixed by ABI. */
#endif

/* Fill out_cfg with documented defaults; NULL-safe no-op. */
FDIT_API void fdit_output_sharpen_default_config(FditOutputSharpenConfig* out_cfg);

/* Luminance-only dual-scale output sharpening (see pipeline contract above).
 * src/dst are device RGB buffers of W*H*3 floats; mask and protect_mask are
 * optional device W*H float maps (NULL skips them entirely, including the
 * overlap checks); cfg is a host pointer; stream may be NULL (default).
 * Returns: 0 success; -1 NULL required pointer (src/dst/cfg);
 *          -2 invalid dims/overflow/misaligned (<4B)/partial src-dst overlap/
 *             mask-or-protect overlap/non-finite or out-of-range cfg;
 *          -3 CUDA error (allocation, launch or synchronization). */
FDIT_API int32_t fdit_output_sharpen_apply_f32(const float* src,
                                               float* dst,
                                               const float* mask,
                                               const float* protect_mask,
                                               int width,
                                               int height,
                                               const FditOutputSharpenConfig* cfg,
                                               cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_OUTPUT_SHARPEN_H */
