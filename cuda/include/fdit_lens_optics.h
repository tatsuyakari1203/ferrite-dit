#ifndef FDIT_LENS_OPTICS_H
#define FDIT_LENS_OPTICS_H

/*
 * Ferrite-DiT Wave FD-W22b — Pure-CUDA Physical Lens Optics (fdit_lens_optics):
 * Cos^4-style smoothstep radial vignette with highlight protection, lateral
 * chromatic aberration (CA) correction/injection via bilinear radial channel
 * resampling, and subtle red-orange film halation (specular excess extraction +
 * 2-iteration separable replicate-padded box blur bloom), for professional
 * studio lens-emulation grading.
 *
 * Two C ABI exports added to libferrite_dit.so:
 *   - `fdit_lens_optics_default_config`: fills the pointer-free POD config with
 *     the documented defaults (NULL-safe no-op).
 *   - `fdit_lens_optics_apply_f32`: full lens pass over device buffers:
 *     src RGB [H,W,3] f32, optional per-pixel effect mask [H,W] f32, dst RGB
 *     [H,W,3] f32 out. Runs entirely on the caller stream.
 *
 * Pipeline contract (all stages run as static kernels on the caller stream):
 *   a) Sanitize: per-channel finite check (non-finite -> exact 0), clamp to [0,1]
 *      BEFORE any powf decode (finite-but-huge inputs such as 3e38f saturate to
 *      white instead of overflowing the decode to Inf -> 0), then sRGB->linear
 *      decode when is_linear==0. Mask m = isfinite(mraw) ?
 *      clamp01(mraw) : 0 (non-finite mask -> 0); invert_mask flips m = 1-m;
 *      effect weight w = opacity * m. A NULL mask means m == 1 everywhere.
 *   b) Lateral CA (when ca_red_cyan != 0 or ca_blue_yellow != 0): R is bilinearly
 *      resampled from the sanitized source at p + dir*(ca_red_cyan*K) pixels and B
 *      at p - dir*(ca_blue_yellow*K) pixels, where K = min(W,H), dir is the unit
 *      radial direction away from (center_x, center_y) in normalized coordinates
 *      (u = x/(W-1), v = y/(H-1); single-row/column images use 0.5), and taps are
 *      replicate-clamped to the image bounds. Within 1e-6 of the exact center the
 *      direction is undefined and the shift is skipped (channel kept unshifted).
 *   c) Radial vignette: r = |p - center| / rmax with rmax = max corner distance in
 *      normalized space (r in [0,1]); roundness warps it monotonically via
 *      rw = r + roundness*0.25*(r*r - r); t = smoothstep(midpoint - feather/2,
 *      midpoint + feather/2, rw); dark = amount*t in [-1,1]. Highlight protection:
 *      when dark > 0 and protect > 0, dark *= (1 - protect*clamp01(luma)) with
 *      Rec.709 luma of the sanitized source channels, so bright highlights keep
 *      their exposure while shadows/mids darken (or brighten for amount < 0).
 *      Channels are multiplied by fac = 1 - dark.
 *   d) Halation bloom (when halation_strength > 0): specular red excess
 *      spec = max(0, R_sanitized - halation_threshold) into a 1-channel plane, then
 *      two iterations of coalesced SMEM replicate-padded separable box blur H+V
 *      (radius halation_radius_px, divisor exactly (2R+1) per pass — identical tap
 *      semantics to fdit_mask_feather — so 4 passes approximate a Gaussian), then a
 *      warm red-orange bloom (1.0, 0.28, 0.04) * strength * blurred-spec is added.
 *   e) Blend: out = clamp01(base + (processed - base) * w) — every effect is thus
 *      attenuated by the mask and opacity; the blended value is clamped to [0,1],
 *      then re-encoded linear->sRGB when is_linear==0 so the output matches the
 *      input color space.
 *
 * Aliasing / allocation policy:
 *   - Identity fast path: opacity == 0 or all effects neutral (vignette_amount == 0,
 *     both CA terms == 0, halation_strength == 0) performs a raw bit-exact D2D copy
 *     guarded by if(dst != src) — never touches masking/sanitization, so NaN/Inf/
 *     3e38f bit patterns survive untouched (0-ULP identity). dst == src there is a
 *     zero-cost no-op returning success.
 *   - Vignette-only active path: pointwise kernel, ZERO internal allocations — safe
 *     for dst == src in-place execution.
 *   - Spatial-sampling paths (any CA term != 0 or halation_strength > 0): one internal
 *     device scratch block (3n floats sanitized copy, plus 2n float blur ping-pong
 *     planes when halation is active) is acquired from a process-wide mutex-guarded
 *     cache (alloc-once: cudaMalloc'd on first use, reused afterwards and only grown
 *     for larger images — never freed per call), so repeated calls pay no allocation
 *     latency; dst == src in-place is therefore always safe too. The first spatial-
 *     sampling call may cudaMalloc inside the call, so these paths are not CUDA-Graph
 *     capturable until the cache is warm; the identity and vignette-only paths are
 *     launch-only and capture-safe. Callers needing graph capture should pre-bake lens
 *     passes or use the vignette-only configuration inside captured graphs.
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
#    define FDIT_LENS_OPTICS_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_LENS_OPTICS_CUDA_RUNTIME_INCLUDED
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

/* Lens-optics configuration (pure-C11 POD: sizeof == 64, alignof == 4). */
typedef struct FditLensOpticsConfig {
    float   vignette_amount;             /* signed radial darkening [-1..1]; <0 brightens corners. Default 0.35f. */
    float   vignette_midpoint;           /* radial falloff center [0.05..0.95]. Default 0.62f. */
    float   vignette_roundness;          /* monotone radial-profile warp [-1..1]; 0 = pure circular. Default 0.0f. */
    float   vignette_feather;            /* falloff band width [0.05..1]. Default 0.45f. */
    float   vignette_highlight_protect;  /* highlight-protection strength [0..1]; bright pixels keep exposure when darkening. Default 0.7f. */
    float   center_x;                    /* optical center u [0..1]. Default 0.5f. */
    float   center_y;                    /* optical center v [0..1]. Default 0.5f. */
    float   ca_red_cyan;                 /* lateral CA red/cyan axis [-0.01..0.01] (fraction of min(W,H) px along outward radial). Default 0.0f. */
    float   ca_blue_yellow;              /* lateral CA blue/yellow axis [-0.01..0.01] (inward-signed opposite of R). Default 0.0f. */
    float   halation_strength;           /* film halation bloom gain [0..1]; 0 disables. Default 0.0f. */
    float   halation_threshold;          /* specular red-excess threshold [0.5..1.0]. Default 0.85f. */
    int32_t halation_radius_px;          /* separable box-blur radius [1..32]. Default 6. */
    float   opacity;                     /* global effect blend [0..1]; 0 = bit-exact identity copy. Default 1.0f. */
    int32_t is_linear;                   /* {0 = sRGB source, 1 = linear source}. Default 0. */
    int32_t invert_mask;                 /* {0,1}; flips the effect mask before weighting. Default 0. */
    float   reserved[1];                 /* padding — ignored by the implementation and never validated. */
} FditLensOpticsConfig;

#if !defined(_MSC_VER)
  #if defined(__cplusplus)
    /* C++ consumers (incl. nvcc's EDG frontend): standard static_assert/alignof. */
    static_assert(sizeof(FditLensOpticsConfig) == 64, "FditLensOpticsConfig must be exactly 64 bytes");
    static_assert(alignof(FditLensOpticsConfig) == 4, "FditLensOpticsConfig must be 4-byte aligned");
  #else
    /* Strict-C11 consumers (gcc -std=c11 -pedantic): _Static_assert/_Alignof. */
    _Static_assert(sizeof(FditLensOpticsConfig) == 64, "FditLensOpticsConfig must be exactly 64 bytes");
    _Static_assert(_Alignof(FditLensOpticsConfig) == 4, "FditLensOpticsConfig must be 4-byte aligned");
  #endif
#else
/* MSVC: no portable static assertion spans its C/C++ language modes; layout is
 * enforced by the runtime sizeof/alignof CHECKs in the test suite instead. */
#endif

/* Fill out_cfg with documented defaults; NULL-safe no-op. */
FDIT_API void fdit_lens_optics_default_config(FditLensOpticsConfig* out_cfg);

/* Physical lens pass over device buffers (see pipeline contract above). src/dst are
 * RGB-interleaved f32 device pointers ([H,W,3]); mask may be NULL (full-strength
 * effects); cfg is a host pointer; stream may be NULL (default). dst may alias src
 * (in-place) in every mode — spatial-sampling modes internally stage through a
 * temporary device buffer that is always freed before return. Returns:
 *   0  success (including the neutral/opacity-0 identity fast path);
 * -1  NULL required pointer (src / dst / cfg);
 * -2  invalid dims / size_t overflow / non-finite or out-of-range cfg fields /
 *     dst-vs-mask and src-vs-dst byte-range overlap rejection (wrap-safe uintptr
 *     arithmetic, partial overlaps included; NULL mask skips its check; exact
 *     dst == src in-place stays legal);
 * -3  CUDA error (identity-copy failure, scratch allocation failure, or launch error). */
FDIT_API int32_t fdit_lens_optics_apply_f32(const float* src, float* dst, const float* mask,
                                            int width, int height,
                                            const FditLensOpticsConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_LENS_OPTICS_H */
