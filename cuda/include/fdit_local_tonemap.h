#ifndef FDIT_LOCAL_TONEMAP_H
#define FDIT_LOCAL_TONEMAP_H

/*
 * Ferrite-DiT Wave FD-W23e — Pure-CUDA Edge-Aware Local Shadow/Highlight Tone
 * Mapping (Durand-style guided log-luminance compression, fdit_local_tonemap)
 * for professional studio HDR shadow recovery & highlight pull-down with a
 * crystal black anchor and halo-free detail preservation.
 *
 * Two C ABI exports added to libferrite_dit.so:
 *   - `fdit_local_tonemap_default_config`: fills the pointer-free POD config
 *     with the documented defaults (NULL-safe no-op). sizeof == 48, alignof == 4.
 *   - `fdit_local_tonemap_apply_f32`: full local tone-map pipeline over RGB
 *     buffers: src RGB [H,W,3] f32 in, dst RGB [H,W,3] f32 out, optional blend
 *     mask [H,W] f32 and optional protect mask [H,W] f32 (either NULL == absent).
 *     Pointers may be host or device-resident: each pointer is classified once
 *     with cudaPointerGetAttributes; host-resident buffers are staged with
 *     cudaMemcpyAsync H2D before the kernels and the result is copied back D2H,
 *     while device-resident buffers are used in place (zero-copy fast path for
 *     large frames). The implementation reuses a process-global mutex-guarded
 *     scratch pool (allocated once on first use, grown on demand, freed at process
 *     exit — zero per-call allocation churn), so
 *     it is NOT CUDA-Graph-capturable by design; pass a real cudaStream_t (or
 *     NULL) for kernel ordering. dst == src (in-place) is fully supported: the
 *     whole source is read into device scratch before any result byte is written.
 *     Partial overlap of dst with src/mask/protect is rejected (-2) via a
 *     wrap-safe uintptr check; exact in-place aliasing dst == src is allowed.
 *
 * Pipeline contract (all stages run as static kernels on the caller stream):
 *   a) Sanitize: per-channel finite check (non-finite -> 0), clamp finite RGB to
 *      [0,1] BEFORE powf when is_linear==0, then sRGB->linear decode when
 *      is_linear==0; Rec.709 luma Y = 0.2126r+0.7152g+0.0722b; log-luminance
 *      L = log2(max(Y, 1e-4)). Mask plane m = invert ? 1-san : san where
 *      san = isfinite(mraw) ? clamp01(mraw) : 0.0f (NULL mask -> m == 1, flipped
 *      to 0 when invert_mask==1). Protect plane p = isfinite(praw) ? clamp01(praw)
 *      : 0.0f (NULL protect -> p == 0 everywhere). Non-finite masks behave as 0.
 *   b) Edge-aware self-guided base layer B = guided_filter(L, L, radius_px,
 *      guided_eps) — He Guided Filter with guide == filter, i.e. exact O(1)-per-
 *      pixel separable sliding-window box means with replicate-padded window
 *      semantics mean_j = (1/(2R+1)) * sum_{i=j-R}^{j+R} x[clamp(i,0,dim-1)] (the
 *      divisor is exactly (2R+1); every replicated boundary tap counts as its own
 *      term — identical semantics to fdit_mask_feather.cu). Fast coalesced 1D row
 *      SMEM H-pass (~2.6 KB SMEM, all 256 threads active) + coalesced FP32 SMEM
 *      32x32 V-pass (grid ((W+31)/32,(H+31)/32), 512 threads / 2 rows each; exact
 *      1/(2R+1) replicate divisor preserved);
 *      var_I = max(0, mean_LL - mean_L^2), a = var_I/(var_I+eps), b = mean_L -
 *      a*mean_L; mean_a/mean_b re-boxed -> B = mean_a*L + mean_b. Detail layer
 *      D = L - B lives only in registers / separate 1-ch temp planes (never in dst).
 *   c) Halo-free tone curve on the base layer (log2 domain): smoothly lift dark
 *      base regions — g_sh = shadow_recover*2.5*w_up*w_dn with w_up ramping over
 *      [A_L, A_L+2] from the black-anchor cutoff A_L = log2(black_anchor*0.03 +
 *      1e-7) (true deep blacks below A_L stay anchored: no hazy lifted gray!) and
 *      w_dn fading out over [-4,-1]; compress bright base regions — g_hl =
 *      highlight_recover*max(0, B+1)*smoothstep([-2.5,-0.5], B) pulling highlights
 *      toward the pivot -1 octave. Recombine L_out = B_adj + (1+detail_boost)*D
 *      with B_adj = B + g_sh - g_hl; Y_out = exp2(L_out).
 *   d) Reconstruct linear RGB preserving chroma ratios: uniform scale s =
 *      clamp(Y_out/max(Y_in,1e-4), 0, 16), new_c = mix(Y_out, c*s, chroma_preserve)
 *      (chroma_preserve==1 keeps exact channel ratios, 0 desaturates to gray);
 *      masked blend out = a_eff*new + (1-a_eff)*Cin_sanitized with
 *      a_eff = opacity*m*(1-p); re-encode sRGB when is_linear==0. All intermediate
 *      RGB is clamped finite [0,1] (3e38f safe).
 *
 * Neutral fast path (opacity == 0 or shadow_recover == 0 && highlight_recover == 0
 * && detail_boost == 0): pure bit-exact copy guarded by if(dst != src) — host-side
 * memcpy for host buffers, UVA cudaMemcpyDefault for device-resident buffers —
 * never touching the compute pipeline, 0-ULP guaranteed.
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
#    define FDIT_LOCAL_TONEMAP_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_LOCAL_TONEMAP_CUDA_RUNTIME_INCLUDED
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

/* Local shadow/highlight tone-map configuration (pure-C11 POD: sizeof == 48,
 * alignof == 4). Every float range test rejects NaN/Inf at validation time. */
typedef struct FditLocalTonemapConfig {
    float   shadow_recover;    /* dark-base lift strength [0..1]. Default 0.6f. */
    float   highlight_recover; /* bright-base compression strength [0..1]. Default 0.6f. */
    float   detail_boost;      /* detail-layer gain offset [-0.5..1.0]. Default 0.25f. */
    int32_t radius_px;         /* guided-filter box radius [4..32]. Default 16. */
    float   guided_eps;        /* GF regularization [1e-4..0.25]. Default 1e-3f. */
    float   black_anchor;      /* deep-black anchor cutoff [0..1] (A_L = log2(a*0.03+1e-7)). Default 0.5f. */
    float   chroma_preserve;   /* chroma-ratio preservation blend [0..1]. Default 1.f. */
    float   opacity;           /* effect blend opacity [0..1]; 0 -> bit-exact copy. Default 1.f. */
    int32_t is_linear;         /* {0 = sRGB in/out decoded to linear inside, 1 = linear in/out}. Default 0. */
    int32_t invert_mask;       /* {0,1}: flip the effective blend mask weight. Default 0. */
    int32_t reserved[2];       /* must be 0 (future ABI). Default {0, 0}. */
} FditLocalTonemapConfig;

/* Layout pins: C++ consumers (nvcc .cu / g++ tests) get static_assert/alignof;
 * strict-C consumers get _Static_assert/_Alignof guarded by !defined(_MSC_VER);
 * MSVC skips both (layout is pinned by the standalone test suite). */
#if defined(__cplusplus)
static_assert(sizeof(FditLocalTonemapConfig) == 48, "FditLocalTonemapConfig must be exactly 48 bytes");
static_assert(alignof(FditLocalTonemapConfig) == 4, "FditLocalTonemapConfig must be 4-byte aligned");
#elif !defined(_MSC_VER)
_Static_assert(sizeof(FditLocalTonemapConfig) == 48, "FditLocalTonemapConfig must be exactly 48 bytes");
_Static_assert(_Alignof(FditLocalTonemapConfig) == 4, "FditLocalTonemapConfig must be 4-byte aligned");
#endif

/* Fill out_cfg with documented defaults; NULL-safe no-op. */
FDIT_API void fdit_local_tonemap_default_config(FditLocalTonemapConfig* out_cfg);

/* Edge-aware local shadow/highlight tone map over RGB buffers (see the pipeline
 * contract above). src/dst/mask/protect_mask may be host or device pointers (see
 * ownership note above); cfg is a host pointer; stream may be NULL (default).
 * dst == src is allowed (in-place); partial overlap of dst with any input is
 * rejected; NULL mask/protect masks are optional and skipped in overlap checks.
 * Returns: 0 success; -1 NULL required pointer (src/dst/cfg); -2 invalid dims /
 * size_t overflow / misaligned (<4B) / partial-overlap rejection / out-of-range or
 * non-finite cfg / nonzero reserved; -3 CUDA error (allocation/copy/launch/sync). */
FDIT_API int32_t fdit_local_tonemap_apply_f32(const float* src, float* dst, const float* mask,
                                              const float* protect_mask, int width, int height,
                                              const FditLocalTonemapConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_LOCAL_TONEMAP_H */
