#ifndef FDIT_SKIN_BLOTCH_V8_H
#define FDIT_SKIN_BLOTCH_V8_H

/*
 * Ferrite-DiT Wave FD-W25a — Pure-CUDA V8 3-Band OKLab Optical Skin-Blotch Evening &
 * Chain-Shielded Frequency Equalizer (fdit_skin_blotch_v8). Continuous optical skin
 * probability in OKLab hue/chroma/luma space (ZERO hard segmentation mask), sunken-blotch-only
 * luma lift via dual-scale He guided macro layer, exact UHF DSLR pore preservation, guided
 * meso-chroma evening with an angel-tan cool shift, gamut-safe OKLab->linear reconstruction via
 * an 18-iteration chroma bisection inside [0, max_lin], display-domain opacity blend against the
 * sanitized input, and an exact 0-ULP raw uint32_t bit-copy shield wherever the chain mask is
 * > 0.15f.
 *
 * Two C ABI exports added to libferrite_dit.so (the ONLY two nm -g T symbols):
 *   - `fdit_skin_blotch_v8_default_config`: fills the pointer-free POD config with the documented
 *     defaults (NULL-safe no-op). sizeof == 64, alignof == 4.
 *   - `fdit_skin_blotch_v8_apply_rgb_f32`: full V8 pipeline over CUDA DEVICE-resident RGB buffers.
 *     Every buffer pointer is a device pointer — ZERO H2D/D2H staging ever happens on the compute
 *     path (the only cudaMemcpy is the bit-exact DeviceToDevice passthrough copy when opacity <= 0).
 *     cfg is a host pointer; stream may be NULL (default stream semantics). dst == src (exact
 *     in-place aliasing) is fully supported and bitwise identical to the out-of-place run; partial
 *     overlap of any two buffers is rejected (-2). Return codes: 0 success, -1 NULL required
 *     argument (d_src/d_dst/cfg), -2 invalid dims / cfg / alignment / partial overlap, -3 CUDA
 *     runtime failure. Exact 0-ULP passthrough: when opacity <= 0 the destination receives a raw
 *     3x-uint32_t bit copy of the source (NaN/Inf/3e38f bit patterns survive untouched), or a
 *     zero-cost no-op when dst == src already.
 *
 * Pipeline contract (all stages run as file-scope static kernels on the caller stream over a
 * process-global mutex-guarded alloc-once device scratch pool — zero per-call malloc/free churn,
 * zero VRAM leak, freed via std::atexit at process exit; the scratch mutex is held across scratch
 * acquisition AND every kernel launch, and an implicit device sync happens only when the pool must
 * grow/realloc):
 *   a) Fused decode + variance horizontal box: one kernel sanitizes src RGB, decodes sRGB->linear
 *      when input_is_linear==0 (fast exp2/log2-domain pow path), extracts OKLab (L0,a0,b0) into
 *      scratch planes and box-filters L0 / L0*L0 along x with exact replicate-padded sliding-window
 *      semantics into scratch planes HU / HU2.
 *   b) Vertical variance composition: var_L = max(0, mean_L2 - mean_L*mean_L) drives the edge guard.
 *   c) Separable Gaussian blur of L0 (radius ceil(3*sig_uhf), sig_uhf = max(1.1, sigma_uhf_4k*s_res))
 *      -> L_smooth; exact UHF residual H_uhf = L0 - L_smooth is re-added in the final kernel.
 *   d) Dual-scale TRUE 2D He guided filter on (guide=L_smooth, src=L_smooth) with replicate-padded
 *      FP32 sliding-window box filters at r_mid/eps_mid and r_broad/eps_broad: box_h of the guide
 *      statistics feeds an element-wise coefficient derivation over the FULL 2D window means, and the
 *      coefficient plane is then boxed again (box_h + box_v) to produce mean_a/mean_b.
 *      L_macro = 0.45*L_mac_mid + 0.55*L_mac_broad.
 *   e) Guided meso-chroma evening: He guided filter (guide=L_smooth, src=a0) and (guide=L_smooth,
 *      src=b0) sharing the r_broad guide statistics with eps_chroma; angel-tan mode adds a cool
 *      a/b shift gated by the current chroma magnitude.
 *   f) Fused reconstruct: continuous p_skin from OKLab hue/chroma/luma smoothstep gates, edge guard
 *      from var_L, protect-mask attenuation, sunken-blotch-only dip lift capped by max_dl_lift,
 *      UHF pore re-addition, chroma evening blend, 18-iteration fixed-L chroma bisection keeping
 *      every linear channel inside [0, max_lin], optional sRGB re-encode, display-domain opacity
 *      blend against the sanitized input, and the exact 0-ULP chain-mask bit shield. ZERO FP64 in
 *      any device stage.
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
#    define FDIT_SKIN_BLOTCH_V8_CUDA_RUNTIME_INCLUDED 1
#  endif
#endif
#ifndef FDIT_SKIN_BLOTCH_V8_CUDA_RUNTIME_INCLUDED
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

/* V8 skin-blotch configuration (pure-C11 POD: sizeof == 64, alignof == 4).
 * Every float range test rejects NaN/Inf at validation time. */
typedef struct FditSkinBlotchV8Config {
    float   luma_lift_strength;  /* sunken-blotch dip lift gain [0..1.5]. Default 0.50f. */
    float   chroma_even_strength;/* meso-chroma evening gain [0..1.5]. Default 0.34f. */
    float   max_dl_lift;         /* per-pixel luma lift ceiling [0..0.25]. Default 0.055f. */
    float   sigma_uhf_4k;        /* UHF Gaussian sigma @4K ref [0.5..6.0], scaled by s_res. Default 1.6f. */
    float   r_mid_4k;            /* mid guided radius @4K ref [4..160], scaled by s_res. Default 52.0f. */
    float   r_broad_4k;          /* broad guided radius @4K ref [8..320], scaled by s_res. Default 136.0f. */
    float   eps_mid;             /* mid guided regularization [1e-5..0.5]. Default 0.0075f. */
    float   eps_broad;           /* broad guided regularization [1e-5..0.5]. Default 0.0120f. */
    float   eps_chroma;          /* chroma guided regularization [1e-5..0.5]. Default 0.0060f. */
    float   edge_var_lo;         /* local-variance edge guard lo [1e-6..0.5]. Default 0.0035f. */
    float   edge_var_hi;         /* local-variance edge guard hi (> edge_var_lo). Default 0.0140f. */
    float   max_lin;             /* gamut ceiling for linear channels [0.5..1.0]. Default 0.985f. */
    float   opacity;             /* effect blend opacity [0..1]; <=0 -> bit-exact passthrough. Default 1.f. */
    int32_t is_angel_tan;        /* {0 = standard skin gates, 1 = tan gates + cool shift}. Default 0. */
    int32_t input_is_linear;     /* {0 = sRGB in/out decoded inside, 1 = linear in/out}. Default 0. */
    uint32_t reserved;           /* must be 0 (future ABI). Default 0. */
} FditSkinBlotchV8Config;

/* Layout pins: C++ consumers (nvcc .cu / g++ tests) get static_assert/alignof;
 * strict-C consumers get _Static_assert/_Alignof guarded by !defined(_MSC_VER);
 * MSVC skips both (layout is pinned by the standalone test suite). */
#if defined(__cplusplus)
static_assert(sizeof(FditSkinBlotchV8Config) == 64, "FditSkinBlotchV8Config must be exactly 64 bytes");
static_assert(alignof(FditSkinBlotchV8Config) == 4, "FditSkinBlotchV8Config must be 4-byte aligned");
#elif !defined(_MSC_VER)
_Static_assert(sizeof(FditSkinBlotchV8Config) == 64, "FditSkinBlotchV8Config must be exactly 64 bytes");
_Static_assert(_Alignof(FditSkinBlotchV8Config) == 4, "FditSkinBlotchV8Config must be 4-byte aligned");
#endif

/* Fill out_cfg with documented defaults; NULL-safe no-op. One of exactly two FDIT_API exports. */
FDIT_API void fdit_skin_blotch_v8_default_config(FditSkinBlotchV8Config* out_cfg);

/* V8 skin-blotch evening over CUDA DEVICE-resident RGB buffers.
 * d_src / d_dst are device [H*W*3] FP32 HWC-interleaved buffers (d_dst == d_src in-place is
 * allowed and bitwise identical to the out-of-place run). d_protect_mask is an optional device
 * [H*W] FP32 plane in [0,1] attenuating w_skin *= (1 - clamp(prot,0,1)) (NULL == absent).
 * d_chain_mask is an optional device [H*W] FP32 plane; wherever chain > 0.15f the destination
 * receives the exact 0-ULP raw uint32_t bit copy of the source pixel (NULL == absent). All
 * pointers must be 4-byte aligned; partial overlap between any two buffers is rejected (-2) while
 * exact dst == src in-place aliasing is allowed. cfg is validated field-by-field (NaN/Inf
 * rejected). stream may be NULL. Returns 0 / -1 / -2 / -3 as documented above. */
FDIT_API int fdit_skin_blotch_v8_apply_rgb_f32(
    const float* d_src,
    float* d_dst,
    const float* d_protect_mask,
    const float* d_chain_mask,
    int width, int height,
    const FditSkinBlotchV8Config* cfg,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FDIT_SKIN_BLOTCH_V8_H */
