/* ============================================================================
 * fdit_skin_retouch.h -- Wave FD-W23b: Pure-CUDA Edge-Preserving Fashion
 * Beauty Skin Retouch & Pore-Lock Surface Smoothing.
 *
 * Two C ABI exports added to libferrite_dit.so:
 *   - `fdit_skin_retouch_default_config`: fills the pointer-free POD config
 *     with the documented defaults (NULL-safe no-op).
 *   - `fdit_skin_retouch_apply_f32`: bilateral skin smoothing with pore-lock
 *     high-frequency re-injection, optional specular shine suppression and
 *     soft skin/protect masking over device RGB buffers [H,W,3] f32.
 *
 * Pipeline contract (all stages run as static kernels on the caller stream):
 *   a) Prepare: per-channel finite check (non-finite -> 0), clamp [0,1] BEFORE
 *      any powf; sRGB->linear decode powf(c, 2.2) when is_linear == 0. Working
 *      space is linear light for every downstream stage.
 *   b) Edge-preserving smoothing: fast separable joint-bilateral approximation
 *      -- coalesced 1D-H pass over SMEM row segments then coalesced 32x8 V-pass,
 *      each tap weighted by spatial Gaussian sigma_s = R/3 times range Gaussian
 *      exp(-(dL)^2 / (2*sigma_r^2)) against the ORIGINAL image Rec.709 luma,
 *      normalized per output pixel (exact identity on flat regions). Strongly
 *      cross-edge taps (eyelashes/lips/jewelry/face chains) get ~0 range weight,
 *      so blotchy mid-frequency tone is smoothed while high-contrast edges stay
 *      crisp (zero plastic skin).
 *   c) Pore-lock micro-detail: exact separable box means of the working image at
 *      radius pore_radius_px (replicate-padded window semantics, divisor exactly
 *      (2r+1)); HF = work - box(work) is re-injected as pore_preserve *
 *      smooth_strength * HF so real skin pores stay crisp instead of being
 *      plastic-smoothed away (gain coupled to the smoothing strength).
 *   d) Shine suppression (optional): pixels whose post-blend Rec.709 luma exceeds
 *      shine_threshold are gently attenuated toward shine_threshold by a
 *      hue-preserving multiplicative scale ramped by (L - thr)/(1 - thr).
 *   e) Masking/blend: effective weight w = opacity * san_mask(skin_mask, invert)
 *      * (1 - san_mask(protect_mask)); a NULL skin_mask contributes weight term
 *      exactly 1 and a NULL protect_mask contributes no protection factor (the
 *      (1 - san_mask(...)) term is exactly 1). Final result is evaluated on the
 *      DEVICE buffers only -- every pointer argument above is a device pointer,
 *      cfg is a host pointer -- as:
 *        result = work + w*[smooth_strength*(smoothed - work)
 *                           + pore_preserve*smooth_strength*HF],
 *      clamped [0,1], non-finite fallback to work, then linear->sRGB encode
 *      powf(c, 1/2.2) when is_linear == 0. dst == src in-place is allowed.
 *
 * Safety: partial src/dst overlap and any dst-vs-mask aliasing are rejected as a
 * silent no-op (uintptr wrap-safe range checks; NULL masks skip their checks).
 * opacity == 0 or (smooth_strength == 0 && shine_suppress == 0) degrades to a
 * bit-exact D2D copy guarded by (dst != src). Internal scratch planes come from an
 * alloc-once mutex-guarded process-lifetime cache (no per-call cudaMalloc; repeated
 * calls keep VRAM delta==0); all kernels are STACK:0 / LOCAL:0 register-only.
 * ==========================================================================*/
#ifndef FDIT_SKIN_RETOUCH_H
#define FDIT_SKIN_RETOUCH_H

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
#    define FDIT_SKIN_RETOUCH_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_SKIN_RETOUCH_CUDA_RUNTIME_INCLUDED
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

/* Skin-retouch configuration (pure-C11 POD: sizeof == 48, alignof == 4). */
typedef struct FditSkinRetouchConfig {
    float   smooth_strength;    /* bilateral blend strength [0..1]. Default 0.65. */
    int32_t spatial_radius_px;  /* separable bilateral half-window [2..16]. Default 6. */
    float   range_sigma;        /* bilateral range Gaussian sigma [0.02..0.40]. Default 0.12. */
    float   pore_preserve;      /* micro-detail re-injection gain [0..1]. Default 1.0. */
    int32_t pore_radius_px;     /* pore box half-radius [1..4]. Default 2. */
    float   shine_suppress;     /* specular glare attenuation gain [0..1]. Default 0.5. */
    float   shine_threshold;    /* Rec.709 luma above which glare ramps [0.65..0.98]. Default 0.85. */
    float   opacity;            /* global effect opacity [0..1]. Default 1.0. */
    int32_t is_linear;          /* {0 = sRGB in/out, 1 = linear in/out}. Default 0. */
    int32_t invert_mask;        /* != 0 inverts the sanitized skin mask term. Default 0. */
    int32_t reserved[2];        /* must be zero; ignored. */
} FditSkinRetouchConfig;

/* Layout guards: hard compile-time check outside MSVC C mode (the contract's
 * #if !defined(_MSC_VER) _Static_assert guard), runtime-checked in tests too. */
#if !defined(_MSC_VER) && !defined(__cplusplus)
_Static_assert(sizeof(FditSkinRetouchConfig) == 48u, "FditSkinRetouchConfig must be exactly 48 bytes");
_Static_assert(_Alignof(FditSkinRetouchConfig) == 4u, "FditSkinRetouchConfig must be 4-byte aligned");
#elif !defined(_MSC_VER) && defined(__cplusplus) && (__cplusplus >= 201703L || (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L))
static_assert(sizeof(FditSkinRetouchConfig) == 48u, "FditSkinRetouchConfig must be exactly 48 bytes");
static_assert(alignof(FditSkinRetouchConfig) == 4u, "FditSkinRetouchConfig must be 4-byte aligned");
#else
/* Legacy compilers: layout is verified by the standalone test suite instead. */
#endif

/* Fill out_cfg with the documented defaults; NULL-safe no-op. */
FDIT_API void fdit_skin_retouch_default_config(FditSkinRetouchConfig* out_cfg);

/* Apply the full retouch pipeline over device buffers. src/dst are interleaved
 * RGB [H,W,3] f32 device pointers (dst == src in-place is allowed); skin_mask and
 * protect_mask are optional [H,W] f32 device maps (NULL skips cleanly); cfg is a
 * host pointer (NULL selects the documented defaults; every field is clamped into
 * its documented range, NaN-safe); stream may be NULL (default stream). Invalid or
 * rejected calls (NULL src/dst, non-positive dims, size overflow, partial src/dst
 * overlap, dst aliasing either mask) are a silent no-op that leaves dst untouched. */
FDIT_API void fdit_skin_retouch_apply_f32(const float* src, float* dst,
                                          const float* skin_mask, const float* protect_mask,
                                          int width, int height,
                                          const FditSkinRetouchConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FDIT_SKIN_RETOUCH_H */
