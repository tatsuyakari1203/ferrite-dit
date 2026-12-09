#ifndef FDIT_DEHAZE_CLARITY_H
#define FDIT_DEHAZE_CLARITY_H

/*
 * Ferrite-DiT Wave FD-W22c — Pure-CUDA Edge-Aware Anti-Veil Optical Dehaze &
 * Local Contrast Pop (fdit_dehaze_clarity) for professional studio image work.
 *
 * Two C ABI exports added to libferrite_dit.so:
 *   - `fdit_dehaze_clarity_default_config`: fills the pointer-free POD config
 *     with the documented defaults (NULL-safe no-op). sizeof == 48, alignof == 4.
 *   - `fdit_dehaze_clarity_apply_f32`: full dehaze/clarity pipeline over DEVICE
 *     buffers: src RGB [H,W,3] f32 in VRAM, dst RGB [H,W,3] f32 out in VRAM,
 *     optional blend mask [H,W] f32 device buffer (NULL == full-strength mask).
 *     Intermediate planes live in ONE persistent grow-only scratch allocation
 *     guarded by a process-wide mutex (zero per-call cudaMalloc/cudaFree/image
 *     memcpys), keeping the whole pipeline far under the 14 ms budget at 26MP.
 *     The deterministic veil auto-estimate synchronizes mid-call, so the entry
 *     point is NOT CUDA-Graph-capturable by design; pass a real cudaStream_t
 *     (or NULL) for kernel ordering. Exact dst == src (in-place) aliasing is
 *     fully supported: the sanitize stage consumes the whole source before any
 *     result byte is written; partial dst/src overlap and dst-vs-mask overlap
 *     (checked ONLY when mask != NULL) are rejected (-2) via wrap-safe uintptr
 *     range checks.
 *
 * Pipeline contract (all stages run as static kernels on the caller stream):
 *   a) Sanitize: per-channel finite check (non-finite -> 0), sRGB->linear decode
 *      when is_linear==0, clamp [0,1]; Rec.709 luma I = 0.2126r+0.7152g+0.0722b;
 *      per-pixel minRGB dark channel dc = min(r,g,b). Mask plane m = invert ?
 *      1-san : san where san = isfinite(mraw) ? clamp01(mraw) : 0.0f (NULL mask
 *      -> m == 1 everywhere, flipped to 0 when invert_mask==1).
 *   b) Atmospheric veil A: airlight_override > 0 uses clamp(override, 0.5, 1.0).
 *      Otherwise deterministic auto-estimate from the top-0.1% dark-channel
 *      pixels: quantized histogram of dc (1024 bins, exact integer atomics),
 *      threshold bin where the descending cumulative count first reaches
 *      K = max(1, n/1000); selected pixels accumulate their sanitized RGB as
 *      exact fixed-point integers (x2^32, u64 atomics — order-independent, bit-
 *      deterministic across runs and identical to the CPU reference); A is the
 *      mean of the three channel means, clamped to [0.25, 1.0].
 *   c) Raw transmission t0 = 1 - omega*dc/A with omega = dehaze_strength, then a
 *      He edge-aware single-channel Guided Filter (guide = I) refines it with
 *      coalesced SMEM sliding-window H+V replicate-padded box passes (radius_px
 *      <= 48, exact 1/(2R+1) divisor semantics). The same means feed a second GF
 *      pass producing the luminance base layer S used by the local-contrast pop.
 *   d) Reconstruct: t_eff = max(ma*I+mb, min_transmission); dehazed channel
 *      J_c = C_c + (C_c - A)*(1/t_eff - 1)*wp with smooth highlight/shadow
 *      protection wp = (1 - highlight_protect*hl_w)*(1 - shadow_protect*sh_w),
 *      hl_w ramping 0->1 over I in [0.75,1], sh_w ramping 0->1 over I in
 *      [0,0.25]; halo-free local contrast detail boost on luminance first:
 *      Ib = clamp01(I + local_contrast*(I - S)), uniform chroma-preserving scale
 *      s = clamp(Ib/max(I,1e-4), 0, 4) applied to all three channels; finally a
 *      masked blend out = J*a + Cin*(1-a) with a = opacity*m against the
 *      sanitized input Cin. All intermediate RGB is clamped finite [0,1]. When
 *      is_linear==0 the final linear-light blend is re-encoded to sRGB (clamped
 *      again), so the output domain matches the sRGB input domain.
 *
 * Neutral fast path (opacity == 0 or dehaze_strength == 0 && local_contrast ==
 * 0): bit-exact device-to-device copy guarded by if(dst != src) — never touches
 * the scratch allocator, 0-ULP guaranteed. Non-finite mask entries behave as
 * 0.0f. Every channel passes through clamp[0,1] BEFORE any powf decode/encode,
 * so finite-but-huge inputs such as 3e38f saturate to exactly 1.0 instead of
 * overflowing to Inf inside powf.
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
#    define FDIT_DEHAZE_CLARITY_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_DEHAZE_CLARITY_CUDA_RUNTIME_INCLUDED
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

/* Dehaze/clarity configuration (pure-C11 POD: sizeof == 48, alignof == 4). */
typedef struct FditDehazeClarityConfig {
    float   dehaze_strength;   /* omega in t = 1 - omega*dc/A [-1..1]. Default 0.75f. */
    float   local_contrast;    /* luminance detail-boost gain [-1..1]. Default 0.35f. */
    int32_t radius_px;         /* guided-filter / box radius [4..48]. Default 16. */
    float   guided_eps;        /* GF regularization [1e-4..0.25]. Default 1e-3f. */
    float   airlight_override; /* >0 -> veil A = clamp(this, 0.5..1.0); <=0 auto top-0.1% estimate [0..1]. Default 0.f. */
    float   min_transmission;  /* transmission floor t_min [0.1..0.9]. Default 0.3f. */
    float   highlight_protect; /* highlight-protection strength [0..1]. Default 0.5f. */
    float   shadow_protect;    /* shadow-protection strength [0..1]. Default 0.5f. */
    float   opacity;           /* effect blend opacity [0..1]; 0 -> bit-exact copy. Default 1.f. */
    int32_t is_linear;         /* {0 = sRGB in decoded to linear AND result re-encoded to sRGB, 1 = linear in/out}. Default 0. */
    int32_t invert_mask;       /* {0,1}: flip the effective blend mask weight. Default 0. */
    int32_t reserved[1];       /* must be 0 (future ABI). Default {0}. */
} FditDehazeClarityConfig;

/* Layout pins: C++ consumers (nvcc .cu / g++ tests) get static_assert/alignof;
 * strict-C consumers get _Static_assert/_Alignof guarded by !defined(_MSC_VER);
 * MSVC skips both (layout is pinned by the standalone test suite). */
#if defined(__cplusplus)
static_assert(sizeof(FditDehazeClarityConfig) == 48, "FditDehazeClarityConfig must be exactly 48 bytes");
static_assert(alignof(FditDehazeClarityConfig) == 4, "FditDehazeClarityConfig must be 4-byte aligned");
#elif !defined(_MSC_VER)
_Static_assert(sizeof(FditDehazeClarityConfig) == 48, "FditDehazeClarityConfig must be exactly 48 bytes");
_Static_assert(_Alignof(FditDehazeClarityConfig) == 4, "FditDehazeClarityConfig must be 4-byte aligned");
#endif

/* Fill out_cfg with documented defaults; NULL-safe no-op. */
FDIT_API void fdit_dehaze_clarity_default_config(FditDehazeClarityConfig* out_cfg);

/* Edge-aware anti-veil dehaze + local contrast pop over device buffers (see the
 * pipeline contract above). src/dst/mask are DEVICE pointers; cfg is a host
 * pointer; stream may be NULL (default). Exact dst == src in-place aliasing is
 * allowed; partial dst/src overlap and (when mask != NULL) dst-vs-mask overlap
 * are rejected. Returns: 0 success; -1 NULL required pointer (src/dst/cfg);
 * -2 invalid dims/size_t overflow/misaligned (<4B)/overlap violations/out-of-
 * range or non-finite cfg/nonzero reserved; -3 CUDA error (scratch allocation/
 * copy/launch/synchronization). */
FDIT_API int32_t fdit_dehaze_clarity_apply_f32(const float* src, float* dst, const float* mask, int width, int height, const FditDehazeClarityConfig* cfg, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_DEHAZE_CLARITY_H */
